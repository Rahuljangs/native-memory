"""Supplementary fixed-input perturbations with original reference bank and budgets."""
from copy import deepcopy
from datetime import datetime, timezone
import json
from pathlib import Path

from library_lab import run_batch
from run_selection import ROOT, HERE, EVIDENCE, load_grid, sha, write, trial, metrics, summarize


def main():
    output=EVIDENCE/'stress'
    result_path=output/'results.json'
    if result_path.exists() or (output/'run-protocol.json').exists():
        raise FileExistsError('Refusing to overwrite a stress run')
    freeze=json.loads((output/'freeze.json').read_text())
    for relative,expected in freeze['source_sha256'].items():
        assert sha(ROOT/relative)==expected,relative
    manifest=json.loads((output/'manifest.json').read_text())
    original=json.loads((HERE/'library_manifest.json').read_text())
    main_result=json.loads((EVIDENCE/'selection.json').read_text())
    write(output/'run-protocol.json',{'created_at_utc':datetime.now(timezone.utc).isoformat(),
        'freeze_sha256':sha(output/'freeze.json'),
        'source_sha256':{str(p.relative_to(ROOT)):sha(p) for p in (Path(__file__),HERE/'run_selection.py',HERE/'json_memory.py',ROOT/'src/attachable_memory/revalidation.py')},
        'classification':'Post-main-result stress with unchanged selectors/budgets and old reference bank. New real-library calls on every unique candidate before old-only eligibility filtering.'})
    grids={}
    for environment in ('old','target'):
        grids[environment]={}
        for library in manifest['environments']:
            requests=[{'procedure_id':p['id'],'variant':'source','split':'downstream','index':i}
                for p in manifest['procedures'] if p['library']==library for i in range(len(p['inputs']['downstream']))]
            receipt=run_batch(library,environment,requests,output/'manifest.json')
            write(output/(environment+'-'+library+'.json'),receipt)
            for row in receipt['rows']:
                grids[environment][(row['procedure_id'],row['index'])]=row
    old_meta,old=load_grid('old')
    target_meta,target=load_grid('target')
    procedures=[]
    eligible=[]
    lookup={}
    for procedure in original['procedures']:
        revised=deepcopy(procedure)
        revised['inputs']['downstream']=[]
        p=next(item for item in manifest['procedures'] if item['id']==procedure['id'])
        for raw_index,query in enumerate(p['inputs']['downstream']):
            old_row=grids['old'][(p['id'],raw_index)]
            allowed=old_row['evaluation']['correct']
            eligible.append({'procedure_id':p['id'],'library':p['library'],'raw_index':raw_index,
                             'eligible':allowed,'old_accepted':old_row['observation']['accepted'],
                             'old_oracle_error':old_row['evaluation']['oracle_error']})
            if allowed:
                index=len(revised['inputs']['downstream'])
                revised['inputs']['downstream'].append(query)
                lookup[(p['id'],index)]=raw_index
                target[(p['id'],'source','downstream',index)]=grids['target'][(p['id'],raw_index)]
        if revised['inputs']['downstream']:
            procedures.append(revised)
    rows=[]
    for library in manifest['environments']:
        fold=next(f for f in main_result['folds'] if f['held_out_library']==library)
        chosen={method:fold['tuning'][method]['chosen_budget'] for method in ('nearest','random')}
        subset=[p for p in procedures if p['library']==library]
        for name,method,budget in [('full','all',6),('selective','nearest',chosen['nearest']),('random_tuned','random',chosen['random'])]:
            results=trial(subset,library,method,budget,old_meta,old,target_meta,target,'stress/'+library+'/'+name)
            rows.extend({**r,'policy':name,'raw_index':lookup[(r['procedure_id'],r['downstream_index'])]} for r in results)
        for p in subset:
            for index,query in enumerate(p['inputs']['downstream']):
                current=target[(p['id'],'source','downstream',index)]
                for name,reuse in [('raw',True),('retire',False)]:
                    rows.append({'procedure_id':p['id'],'library':library,'downstream_index':index,
                        'raw_index':lookup[(p['id'],index)],'query':query,'policy':name,**metrics(reuse,current,0)})
    result={'schema':'nmem-supplementary-input-stress-v1','freeze_sha256':sha(output/'freeze.json'),
        'attempted_transformations':freeze['attempts'],'unique_candidates':len(eligible),
        'eligible_candidates':sum(r['eligible'] for r in eligible),'eligible_procedures':len(procedures),
        'eligibility':eligible,'rows':rows,
        'summary':{name:summarize([r for r in rows if r['policy']==name]) for name in ('raw','retire','full','selective','random_tuned')},
        'scope':'Post-main-result deterministic perturbations. Old-only eligibility, no policy retuning. No new tool families or LLM calls.'}
    write(result_path,result)
    print(json.dumps({k:v for k,v in result.items() if k not in ('rows','eligibility')}))


if __name__=='__main__':
    main()
