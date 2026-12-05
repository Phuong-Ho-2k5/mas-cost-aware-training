"""Regressions for the recorded round-4 Analysis → Planner failure."""
from copy import deepcopy
import json
from pathlib import Path

import pytest

from mas_demo.agents.analysis import diagnose
from mas_demo.agents.analysis_validation import validate_hypotheses
from mas_demo.agents.planner import plan_with_agent
from mas_demo.configuration import ProposalError, compile_plan, training_capabilities
from mas_demo.contracts import (
    DiagnosisReport, EpochLogHypothesesResponse, EvidenceWindow, TaskSpec,
    TrainingConfig, ConfigPlanResponse,
)
from mas_demo.observation.facts import build_config_facts


@pytest.fixture
def case():
    return json.loads((Path(__file__).parent / 'fixtures/round4.json').read_text(encoding='utf-8'))


def grounded(case):
    result = deepcopy(case['hypotheses_response'])
    descriptions = [
        ('momentum lớn có thể duy trì dao động.', 'Quán tính cập nhật', 'momentum', 0.9, 'active_effect'),
        ('batch_size nhỏ có thể gây nhiễu cập nhật.', 'Nhiễu lấy mẫu', 'batch_size', 1, 'setting'),
        ('Thiếu weight_decay có thể làm giảm khả năng tổng quát.', 'Thiếu regularization', 'weight_decay', 0.0, 'missing_effect'),
    ]
    for h, (cause, mechanism, field, value, claim) in zip(result['hypotheses'], descriptions):
        h.update(cause=cause, mechanism=mechanism,
                 config_claims=[dict(field=field, observed_value=value, claim=claim)])
    return result


class RecordedGateway:
    """Only the external model is replaced; all local validation stays real."""
    def __init__(self, outputs):
        self.outputs = iter(outputs)
        self.inputs = []

    def structured(self, role, payload, response_type, instruction):
        self.inputs.append(deepcopy(payload))
        return response_type.model_validate(next(self.outputs)), dict(attempts=1, latency_seconds=0)


def errors(case, response):
    return validate_hypotheses(EpochLogHypothesesResponse.model_validate(response),
        EvidenceWindow.model_validate(case['evidence']), [],
        build_config_facts(TrainingConfig.model_validate(case['current_config'])))


def test_analysis_grounding_survives_planner_handoff(case):
    outputs = grounded(case)
    gateway = RecordedGateway([
        dict(status='DIAGNOSED', evidence_epochs=[1, 2], reason='Các metric dao động.'),
        outputs, case['plan_response'],
    ])
    spec = TaskSpec.model_validate(case['spec'])
    evidence = EvidenceWindow.model_validate(case['evidence'])
    config = TrainingConfig.model_validate(case['current_config'])
    diagnosis, _ = diagnose(spec, evidence, [], gateway=gateway, current_config=config)
    plan_with_agent(spec, diagnosis, evidence, config, training_capabilities(), [], 4, 16, gateway=gateway)
    received = gateway.inputs[-1]['diagnosis']['hypotheses']
    assert received == outputs['hypotheses']
    momentum, = [f for f in gateway.inputs[1]['config_facts'] if f['field'] == 'momentum']
    assert momentum == dict(field='momentum', value=0.9, active=True)


def test_original_round4_unclaimed_configuration_is_rejected(case):
    found = errors(case, case['hypotheses_response'])
    assert any(e['code'] == 'undeclared_config_claim' and 'momentum' in e['fields'] for e in found)


@pytest.mark.parametrize('text', ['Optimizer không có momentum.', 'momentum không hoạt động.',
                                  'Optimizer has no momentum.', 'Momentum is disabled.'])
def test_false_absence_cannot_hide_behind_correct_setting_claim(case, text):
    response = grounded(case)
    response['hypotheses'][0].update(cause=text, config_claims=[
        dict(field='optimizer', observed_value='sgd', claim='setting'),
        dict(field='momentum', observed_value=0.9, claim='setting'),
    ])
    assert any(e['code'] == 'contradictory_config_prose' and e['fields'] == ['momentum']
               for e in errors(case, response))


@pytest.mark.parametrize('text', ['momentum thấp có thể làm chậm cập nhật.',
                                  'momentum không đủ lớn để ổn định cập nhật.',
                                  'momentum không phải nguyên nhân đã được chứng minh.',
                                  'Không thiếu momentum; momentum lớn có thể duy trì dao động.',
                                  'No momentum instability is observed.',
                                  'momentum không hoạt động như mong muốn.'])
def test_setting_quality_is_not_confused_with_absence(case, text):
    response = grounded(case)
    response['hypotheses'][0]['cause'] = text
    assert errors(case, response) == []


def test_true_disabled_momentum_is_allowed(case):
    case['current_config']['momentum'] = 0.0
    response = grounded(case)
    response['hypotheses'][0].update(cause='Không có momentum có thể làm cập nhật nhiễu.',
        config_claims=[dict(field='momentum', observed_value=0.0, claim='missing_effect')])
    assert errors(case, response) == []


@pytest.mark.parametrize('text', ['grad_clip_norm vẫn hoạt động.', 'Gradient clipping is active.'])
def test_disabled_clipping_cannot_be_described_as_active(case, text):
    response = grounded(case)
    response['hypotheses'][0].update(cause=text, mechanism='Tác động clipping',
        config_claims=[dict(field='grad_clip_norm', observed_value=None, claim='setting')])
    assert any(e['code'] == 'contradictory_config_prose' and e['fields'] == ['grad_clip_norm']
               for e in errors(case, response))


def test_non_configuration_hypothesis_can_have_no_claims(case):
    response = grounded(case)
    response['hypotheses'][0].update(cause='Nhãn nhiễu có thể giới hạn khả năng học.',
                                     mechanism='Nhiễu nhãn', config_claims=[])
    assert errors(case, response) == []


def test_generic_regularization_is_not_assumed_to_be_weight_decay(case):
    response = grounded(case)
    response['hypotheses'][0].update(cause='Thiếu dropout regularization có thể gây quá khớp.',
                                     mechanism='Chính quy hóa bằng dropout', config_claims=[])
    assert errors(case, response) == []


def test_duplicate_feedback_lists_all_three_patches(case):
    config = TrainingConfig.model_validate(case['current_config'])
    with pytest.raises(ProposalError) as caught:
        compile_plan(config, ConfigPlanResponse.model_validate(case['plan_response']),
                     TaskSpec.model_validate(case['spec']).policy, [1, 2, 3, 4], 16,
                     {'1': 1, '2': 2, '3': 3})
    info = caught.value.as_dict()
    assert info['code'] == 'DUPLICATE_CONFIG'
    group, = info['duplicate_groups']
    assert group['proposal_ids'] == ['1', '2', '3']
    assert group['hypothesis_ids'] == ['1', '2', '3']
    assert group['config_hash'] == 'b907a26aa0cce998d8435b244cfe6d9e417ea5af80e9a035a298378d790e2143'
    assert group['patches'] == [p['patch']['changes'] for p in case['plan_response']['proposals']]


def test_legacy_diagnosis_still_loads(case):
    hypotheses = [{k: v for k, v in h.items() if k not in ('mechanism', 'config_claims')}
                  for h in case['hypotheses_response']['hypotheses']]
    result = DiagnosisReport(status='DIAGNOSED', mode='vllm', hypotheses=hypotheses)
    assert len(result.hypotheses) == 3


def test_distinct_minimal_plan_still_compiles(case):
    response = deepcopy(case['plan_response'])
    for proposal, change in zip(response['proposals'],
                                [dict(momentum=0.5), dict(batch_size=8), dict(weight_decay=0.001)]):
        proposal['patch']['changes'] = change
    plan = compile_plan(TrainingConfig.model_validate(case['current_config']),
        ConfigPlanResponse.model_validate(response), TaskSpec.model_validate(case['spec']).policy,
        [1, 2, 3, 4], 16, {'1': 1, '2': 2, '3': 3})
    assert len({c.config_hash for c in plan.candidates}) == 3
    assert [list(c.diff) for c in plan.candidates] == [['momentum'], ['batch_size'], ['weight_decay']]


def test_round_replay_repairs_duplicate_plan_without_mutating_source(case):
    from mas_demo.llm.round_replay import run_round_replay
    original = deepcopy(case)
    fixed = deepcopy(case['plan_response'])
    for p, change in zip(fixed['proposals'],
                         [dict(momentum=0.5), dict(batch_size=8), dict(weight_decay=0.001)]):
        p['patch']['changes'] = change
    gateway = RecordedGateway([
        dict(status='DIAGNOSED', evidence_epochs=[1, 2], reason='Các metric dao động.'),
        grounded(case), case['plan_response'], fixed,
    ])
    events = []
    report = run_round_replay(case, gateway, emit=events.append)
    assert report['outcome'] == 'ready'
    assert report['grounding_preserved'] is True
    assert len(report['compiled_plan']['candidates']) == 3
    assert len(report['planning']) == 2
    assert gateway.inputs[-1]['validation_errors'][0]['duplicate_groups'][0]['proposal_ids'] == ['1', '2', '3']
    assert report['original']['hypothesis_errors']
    assert report['original']['plan_errors'][0]['code'] == 'DUPLICATE_CONFIG'
    assert report['manual_review_pending'] is True
    assert case == original
    assert [e['kind'] for e in events] == ['diagnosis', 'planning', 'planning']


def test_round_replay_stops_when_analysis_repeats_false_claims(case):
    from mas_demo.llm.round_replay import run_round_replay
    gateway = RecordedGateway([
        dict(status='DIAGNOSED', evidence_epochs=[1, 2], reason='Các metric dao động.'),
        case['hypotheses_response'], case['hypotheses_response'],
    ])
    report = run_round_replay(case, gateway)
    assert report['outcome'] == 'analysis_failed'
    assert report['compiled_plan'] is None
    assert report['planning'] == []


def test_round_replay_does_not_count_abstention_as_success(case):
    from mas_demo.llm.round_replay import run_round_replay
    gateway = RecordedGateway([dict(status='ABSTAIN', evidence_epochs=[], reason='Chưa đủ bằng chứng.')])
    report = run_round_replay(case, gateway)
    assert report['outcome'] == 'analysis_abstained'
    assert report['compiled_plan'] is None


def test_planner_only_replay_is_explicit_and_validates_supplied_hypotheses(case):
    from mas_demo.llm.round_replay import run_round_replay
    case['provided_hypotheses'] = grounded(case)
    fixed = deepcopy(case['plan_response'])
    for p, change in zip(fixed['proposals'],
                         [dict(momentum=0.5), dict(batch_size=8), dict(weight_decay=0.001)]):
        p['patch']['changes'] = change
    report = run_round_replay(case, RecordedGateway([fixed]))
    assert report['mode'] == 'planner_only'
    assert report['outcome'] == 'ready'
    case['provided_hypotheses'] = case['hypotheses_response']
    report = run_round_replay(case, RecordedGateway([]))
    assert report['mode'] == 'planner_only'
    assert report['outcome'] == 'analysis_failed'
    assert report['planning'] == []


def test_load_round_uses_saved_inputs_not_latest_state(case, tmp_path):
    from mas_demo.llm.round_replay import load_round
    (tmp_path / 'config.json').write_text(json.dumps(case['spec']), encoding='utf-8')
    (tmp_path / 'state.json').write_text('{"epoch":999}', encoding='utf-8')
    events = [
        dict(kind='evidence', evidence=case['evidence']),
        dict(kind='diagnosis', round=4, metadata=dict(calls=[
            dict(stage='hypotheses', output=case['hypotheses_response'])])),
        dict(kind='planning', round=4, response=case['plan_response'], metadata=dict(
            input_payload=dict(evidence=case['evidence'], current_config=case['current_config'], history=[],
                               diagnosis=dict(hypotheses=case['hypotheses_response']['hypotheses'][:1])))),
    ]
    log = tmp_path / 'events.jsonl'
    log.write_text(''.join(json.dumps(e)+'\n' for e in events), encoding='utf-8')
    before = log.read_bytes()
    result = load_round(tmp_path, 4)
    assert result['evidence'] == case['evidence']
    assert result['current_config'] == case['current_config']
    assert result['hypotheses_response'] == case['hypotheses_response']
    assert result['plan_hypotheses'] == case['hypotheses_response']['hypotheses'][:1]
    assert log.read_bytes() == before
    with pytest.raises(ValueError, match='round'):
        load_round(tmp_path, 999)


@pytest.mark.parametrize('count', [1, 2])
def test_analysis_and_planner_support_one_trial_per_retained_hypothesis(case, count):
    from jsonschema import Draft202012Validator
    from mas_demo.llm.gateway import response_schema
    from mas_demo.llm.round_replay import run_round_replay
    from mas_demo.control.controller import admit_plan
    from mas_demo.control.budget import BudgetLedger
    hypotheses = grounded(case)
    hypotheses['hypotheses'] = hypotheses['hypotheses'][:count]
    plan = deepcopy(case['plan_response'])
    plan['proposals'] = plan['proposals'][:count]
    for p, change in zip(plan['proposals'], [dict(momentum=0.5), dict(batch_size=8)]):
        p['patch']['changes'] = change
    gateway = RecordedGateway([
        dict(status='DIAGNOSED', evidence_epochs=[1, 2], reason='Các metric dao động.'),
        hypotheses, plan,
    ])
    report = run_round_replay(case, gateway)
    assert report['outcome'] == 'ready'
    assert len(report['compiled_plan']['candidates']) == count
    assert gateway.inputs[-1]['required_trial_count'] == count
    schema = response_schema('planner', ConfigPlanResponse, payload=gateway.inputs[-1])
    Draft202012Validator(schema).validate(plan)
    extra = deepcopy(plan)
    extra['proposals'].append(deepcopy(plan['proposals'][0]))
    assert not Draft202012Validator(schema).is_valid(extra)
    from mas_demo.contracts import CompiledPlan
    admission = admit_plan(CompiledPlan.model_validate(report['compiled_plan']), BudgetLedger(1000),
        1, 0, 0, 16, 4, current_config=TrainingConfig.model_validate(case['current_config']),
        train_samples=700, max_trials=3)
    assert len(admission.approved) == count


def test_duplicate_hypotheses_keep_priority_and_raw_audit(case):
    hypotheses = grounded(case)
    hypotheses['hypotheses'][1].update(
        cause=hypotheses['hypotheses'][0]['cause'].upper(),
        mechanism=hypotheses['hypotheses'][0]['mechanism'],
        config_claims=deepcopy(hypotheses['hypotheses'][0]['config_claims']))
    hypotheses['hypotheses'].reverse()
    gateway = RecordedGateway([
        dict(status='DIAGNOSED', evidence_epochs=[1, 2], reason='Các metric dao động.'), hypotheses,
    ])
    result, meta = diagnose(TaskSpec.model_validate(case['spec']),
        EvidenceWindow.model_validate(case['evidence']), [], gateway=gateway,
        current_config=TrainingConfig.model_validate(case['current_config']))
    assert result is not None
    assert [(h.hypothesis_id, h.rank) for h in result.hypotheses] == [('1', 1), ('3', 2)]
    assert meta['calls'][-1]['output']['hypotheses'] == hypotheses['hypotheses']
    assert meta['calls'][-1]['selection']['dropped'][0]['hypothesis_id'] == '2'
    assert meta['calls'][-1]['selection']['dropped'][0]['duplicate_of'] == '1'
    assert meta['generated_hypotheses'] == [h.model_dump() for h in result.hypotheses]


def test_same_mechanism_does_not_create_another_trial(case):
    hypotheses = grounded(case)
    for h in hypotheses['hypotheses'][1:]:
        h['mechanism'] = hypotheses['hypotheses'][0]['mechanism']
    gateway = RecordedGateway([
        dict(status='DIAGNOSED', evidence_epochs=[1, 2], reason='Các metric dao động.'), hypotheses,
    ])
    result, _ = diagnose(TaskSpec.model_validate(case['spec']), EvidenceWindow.model_validate(case['evidence']),
        [], gateway=gateway, current_config=TrainingConfig.model_validate(case['current_config']))
    assert result is not None
    assert [(h.hypothesis_id, h.rank) for h in result.hypotheses] == [('1', 1)]


@pytest.mark.parametrize('count', [1, 2])
def test_missing_or_repeated_trial_is_rejected_for_variable_counts(case, count):
    ranks = {str(i): i for i in range(1, count + 1)}
    plan = deepcopy(case['plan_response'])
    plan['proposals'] = plan['proposals'][:count]
    plan['proposals'].append(deepcopy(plan['proposals'][0]))
    with pytest.raises(ProposalError) as caught:
        compile_plan(TrainingConfig.model_validate(case['current_config']),
            ConfigPlanResponse.model_validate(plan), TaskSpec.model_validate(case['spec']).policy,
            [1, 2, 3, 4], 16, ranks)
    assert caught.value.code == 'HYPOTHESIS_COVERAGE'


@pytest.mark.parametrize('count', [0, 4])
def test_generated_hypotheses_cannot_be_empty_or_exceed_three(case, count):
    from pydantic import ValidationError
    response = grounded(case)
    response['hypotheses'] = [deepcopy(response['hypotheses'][0]) for _ in range(count)]
    with pytest.raises(ValidationError):
        EpochLogHypothesesResponse.model_validate(response)


def test_duplicate_selection_does_not_hide_invalid_retained_claim(case):
    hypotheses = grounded(case)
    hypotheses['hypotheses'][0]['cause'] = 'Không có momentum.'
    hypotheses['hypotheses'][1] = deepcopy(hypotheses['hypotheses'][0])
    hypotheses['hypotheses'][1].update(hypothesis_id='2', rank=2)
    gateway = RecordedGateway([
        dict(status='DIAGNOSED', evidence_epochs=[1, 2], reason='Các metric dao động.'),
        hypotheses, hypotheses,
    ])
    result, meta = diagnose(TaskSpec.model_validate(case['spec']), EvidenceWindow.model_validate(case['evidence']),
        [], gateway=gateway, current_config=TrainingConfig.model_validate(case['current_config']))
    assert result is None
    assert meta['outcome'] == 'hypothesis_generation_failed'
    assert meta['calls'][-1]['selection']['kept_count'] == 2
    assert any(e['code'] == 'contradictory_config_prose' for e in meta['calls'][-1]['validation_errors'])


def test_equal_priority_on_different_retained_causes_is_rejected(case):
    hypotheses = grounded(case)
    hypotheses['hypotheses'][1]['rank'] = 1
    gateway = RecordedGateway([
        dict(status='DIAGNOSED', evidence_epochs=[1, 2], reason='Các metric dao động.'),
        hypotheses, hypotheses,
    ])
    result, meta = diagnose(TaskSpec.model_validate(case['spec']), EvidenceWindow.model_validate(case['evidence']),
        [], gateway=gateway, current_config=TrainingConfig.model_validate(case['current_config']))
    assert result is None
    assert any(e['code'] == 'invalid_hypothesis_ranking' for e in meta['calls'][-1]['validation_errors'])


@pytest.mark.parametrize('count', [1, 2])
def test_grounded_analysis_schema_accepts_fewer_than_three(case, count):
    from jsonschema import Draft202012Validator
    from mas_demo.llm.gateway import response_schema
    data = grounded(case)
    data['hypotheses'] = data['hypotheses'][:count]
    schema = response_schema('analysis_hypotheses', EpochLogHypothesesResponse, payload=dict(
        input_format='epoch_logs', evidence=case['evidence'], current_config=case['current_config']))
    Draft202012Validator(schema).validate(data)
    data['hypotheses'] = []
    assert not Draft202012Validator(schema).is_valid(data)


def test_replay_audits_historical_plan_against_retained_hypotheses(case):
    from mas_demo.llm.round_replay import run_round_replay
    raw = grounded(case)
    for h in raw['hypotheses'][1:]:
        h.update(cause=raw['hypotheses'][0]['cause'], mechanism=raw['hypotheses'][0]['mechanism'],
                 config_claims=deepcopy(raw['hypotheses'][0]['config_claims']))
    case['hypotheses_response'] = raw
    case['plan_hypotheses'] = [raw['hypotheses'][0]]
    case['plan_response']['proposals'] = case['plan_response']['proposals'][:1]
    case['provided_hypotheses'] = raw
    report = run_round_replay(case, RecordedGateway([case['plan_response']]))
    assert report['outcome'] == 'ready'
    assert report['original']['hypothesis_errors']  # Raw response still shows duplicates.
    assert report['original']['plan_errors'] == []  # The saved one-trial plan was correct.
