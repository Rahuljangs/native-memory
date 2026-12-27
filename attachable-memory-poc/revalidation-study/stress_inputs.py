"""Predeclared supplementary input stress; no target or selector-outcome access."""
from copy import deepcopy
import json
import re

TRANSFORMS = ('increment', 'decrement', 'halve', 'zero')


def number(value, mode):
    if mode == 'increment':
        return value + 1
    if mode == 'decrement':
        return value - 1
    if mode == 'halve':
        return value // 2 if type(value) is int else value / 2
    if mode == 'zero':
        return type(value)(0)
    raise ValueError(mode)


def mutate(value, mode):
    if isinstance(value, dict):
        return {k:mutate(v,mode) for k,v in value.items()}
    if isinstance(value, list):
        return [mutate(v,mode) for v in value]
    if type(value) in (int,float):
        return number(value,mode)
    if isinstance(value,str) and re.fullmatch(r'-?\d+',value):
        return str(number(int(value),mode))
    return deepcopy(value)


def canonical(value):
    return json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False)


def challenge(manifest):
    result = deepcopy(manifest)
    attempts=[]
    for procedure in result['procedures']:
        old = deepcopy(procedure['inputs'])
        seen={canonical(v) for values in old.values() for v in values}
        accepted=[]
        for index,base in enumerate(old['downstream']):
            for mode in TRANSFORMS:
                candidate=mutate(base,mode)
                key=canonical(candidate)
                unique=key not in seen
                attempts.append({'procedure_id':procedure['id'],'base_index':index,'transform':mode,
                                 'candidate':candidate,'unique_new_input':unique,
                                 'challenge_index':len(accepted) if unique else None})
                if unique:
                    seen.add(key)
                    accepted.append(candidate)
        procedure['inputs']['downstream']=accepted
    result['classification']='Supplementary post-main-result stress. Original sources, old bank and policy unchanged; numeric perturbations of two original downstream inputs.'
    return result,attempts
