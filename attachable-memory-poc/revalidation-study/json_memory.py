"""Persisted JSON control with the same explicit lifecycle, not a naive stale file."""
from copy import deepcopy
import json
from pathlib import Path
from attachable_memory.revalidation import canonical, digest


class JsonProcedureMemory:
    def __init__(self, path):
        self.path = Path(path)
        self.state = json.loads(self.path.read_text()) if self.path.exists() else {'revision': 0, 'records': {}, 'receipts': {}}

    def _save(self):
        self.path.write_text(canonical(self.state))

    def _put(self, key, value):
        previous = self.state['records'].get(key)
        if previous and canonical(previous['value']) == canonical(value):
            return
        self.state['revision'] += 1
        self.state['records'][key] = {'value': deepcopy(value), 'revision': self.state['revision']}
        self._save()

    def set_environment(self, package, fingerprint):
        self._put('environment:' + package, fingerprint)

    def install(self, procedure_id, document, observed_packages):
        self._put('procedure:' + procedure_id, {'id': procedure_id, 'document': document,
            'observed_packages': sorted(set(observed_packages)), 'document_sha256': digest(document)})

    def capture(self, procedure_id, *, input_scope, validator):
        record = self.state['records']['procedure:' + procedure_id]
        procedure = deepcopy(record['value'])
        keys = ['procedure:' + procedure_id] + ['environment:' + p for p in procedure['observed_packages']]
        return {'procedure_id': procedure_id, 'procedure': procedure,
                'environments': {p: deepcopy(self.state['records']['environment:'+p]['value']) for p in procedure['observed_packages']},
                'versions': {key: self.state['records'][key]['revision'] for key in keys},
                'input_scope': deepcopy(input_scope), 'validator': validator,
                'artifact_key': 'validation:' + digest({'procedure_id': procedure_id, 'input_scope': input_scope, 'validator': validator})}

    def _current(self, ticket):
        return all(self.state['records'].get(k, {}).get('revision') == v for k, v in ticket['versions'].items())

    def record(self, ticket, probes):
        if not self._current(ticket):
            raise ValueError('Stale JSON ticket')
        if not isinstance(probes, list) or not probes:
            raise ValueError('At least one executed probe is required')
        normalized, seen = [], set()
        for probe in probes:
            if not isinstance(probe, dict) or set(probe) != {'id', 'input', 'expected', 'observation'}:
                raise ValueError('Probe must contain id, input, expected and observation only')
            identifier = probe['id']
            if not isinstance(identifier, str) or not identifier:
                raise ValueError('Identifiers must be nonempty strings')
            if identifier in seen:
                raise ValueError('Duplicate probe ID')
            seen.add(identifier)
            observation = probe['observation']
            if not isinstance(observation, dict) or type(observation.get('accepted')) is not bool:
                raise ValueError('Probe observation requires accepted boolean')
            if observation['accepted'] and 'result' not in observation:
                raise ValueError('Accepted probe observation requires an explicit result')
            matched = observation['accepted'] and canonical(observation.get('result')) == canonical(probe['expected'])
            normalized.append({**deepcopy(probe), 'matches_old_observation': matched})
        receipt = {'schema': 'scoped-procedure-validation-v1', 'procedure_id': ticket['procedure_id'],
                   'procedure_sha256': ticket['procedure']['document_sha256'], 'environments': ticket['environments'],
                   'input_scope': ticket['input_scope'], 'validator': ticket['validator'], 'probes': normalized,
                   'reuse': all(p['matches_old_observation'] for p in normalized),
                   'claim': 'Observed probe compatibility within host-declared scope; not a semantic proof'}
        self.state['receipts'][ticket['artifact_key']] = {'versions': ticket['versions'], 'receipt': receipt}
        self._save()
        return deepcopy(receipt)

    def lookup(self, ticket):
        if not self._current(ticket):
            raise ValueError('Stale JSON ticket')
        stored = self.state['receipts'].get(ticket['artifact_key'])
        if stored and stored['versions'] == ticket['versions']:
            return deepcopy(stored['receipt'])
        return None
