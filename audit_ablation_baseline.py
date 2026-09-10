"""P0 기준표·분할을 기존 파일로 감사한다. 학습·추론 없이 식별정보 없는 집계만 저장한다."""

import argparse
import datetime
import json
from pathlib import Path

import numpy as np
import pandas as pd

from collect_results import SourceLog, collect_development, criteria_margins, write_csv
from stats.metrics import CLASS_LABELS, metrics_from_predictions
from stats.probability_loader import load_sources
from analyze_statistics import parse_manifest
from trainer.branches import file_sha256


METRICS = ['accuracy', 'macro_f1', 'macro_auroc']


def patient_overlap_counts(cohort, assignment):
    """병원등록번호는 메모리 안에서만 사용하고 경계별 고유 환자 수만 반환한다."""
    development = cohort.loc[cohort['split'] == 'train'].merge(
        assignment[['patient_id', 'fold']], on='patient_id', how='left', validate='one_to_one')
    if development['fold'].isna().any():
        raise ValueError('development 환자 중 fold 배정이 없는 행이 있다')
    sizes = cohort.groupby('patient_key').size()
    split_counts = cohort.groupby('patient_key')['split'].nunique()
    dev_sizes = development.groupby('patient_key').size()
    dev_folds = development.groupby('patient_key')['fold'].nunique()
    test = cohort.loc[cohort['split'] == 'val']
    rows = [
        ('total_scans', len(cohort)), ('unique_patients', len(sizes)),
        ('duplicate_patient_groups', (sizes > 1).sum()), ('duplicate_scans', (sizes - 1).sum()),
        ('development_unique_patients', development.patient_key.nunique()),
        ('test_unique_patients', test.patient_key.nunique()),
        ('development_test_crossing_patients', (split_counts > 1).sum()),
        ('development_duplicate_patient_groups', (dev_sizes > 1).sum()),
        ('development_cross_fold_patients', (dev_folds > 1).sum()),
        ('development_same_fold_duplicate_patients', ((dev_sizes > 1) & (dev_folds == 1)).sum()),
        ('test_duplicate_patient_groups', (test.groupby('patient_key').size() > 1).sum()),
        ('duplicate_groups_with_different_labels', (cohort.groupby('patient_key').severity.nunique() > 1).sum()),
    ]
    for fold in sorted(development['fold'].unique()):
        training = set(development.loc[development.fold != fold, 'patient_key'])
        validation = development.loc[development.fold == fold, 'patient_key']
        rows += [(f'fold_{int(fold)}_train_validation_shared_patients', len(training & set(validation))),
                 (f'fold_{int(fold)}_affected_validation_scans', validation.isin(training).sum())]
    return pd.DataFrame([{'measure': name, 'count': int(count)} for name, count in rows])


def audit(spec, output_dir, cohort_path, crf_path, manifest_path):
    output_dir = Path(output_dir)
    log, checks = SourceLog(), []
    for name, path in (('manifest', manifest_path), ('audit_code', __file__), ('collector_code', 'collect_results.py')):
        log.note('p0', name, str(path))

    def check(name, passed, detail):
        checks.append({'check': name, 'status': 'PASS' if passed else 'FAIL', 'detail': detail})

    def read(path, name):
        return log.read_csv('p0', name, str(path))

    development = spec['development']
    evaluation = Path(development['evaluation'])
    settings = read(evaluation / 'run_settings.csv', 'development_settings').iloc[0]
    stage2_settings = read(Path(development['stage2_grid']) / 'stage2_run_settings.csv', 'stage2_settings').iloc[0]
    features = read(settings['features'], 'features')
    assignment = read(stage2_settings['fold_assignment'], 'fold_assignment')
    dev = features.loc[features.data_source == 'train'].set_index('case_id').sort_index()
    test = features.loc[features.data_source == 'val'].set_index('case_id').sort_index()
    check('cohort_sizes', len(dev) == 322 and len(test) == 83 and len(features) == 405,
          f'development={len(dev)}, test={len(test)}, total={len(features)}')
    assigned = assignment.set_index('case_id').sort_index()
    check('assignment_cases_labels', assigned.index.is_unique and assigned.index.equals(dev.index)
          and assigned.severity.equals(dev.severity), 'development cases, labels')
    check('label_order', assigned.label_idx.equals(assigned.severity.map(dict(zip(CLASS_LABELS, range(3))))),
          'normal, nonsevere, severe')
    check('folds', set(assignment.fold) == set(range(1, 6)), 'classification folds 1..5')

    # 경로가 같아도 내용이 바뀌었을 수 있으므로 당시 기록한 해시와 대조한다.
    for key in ('features', 'fold_assignment', 'banks'):
        check(f'stage2_{key}_hash', file_sha256(stage2_settings[key]) == stage2_settings[f'{key}_sha256'],
              'recorded SHA256 vs current file')
    check('shared_features', Path(settings['features']).resolve() == Path(stage2_settings['features']).resolve(),
          'four-model evaluation and final gated use the same feature CSV')
    provenance_path = Path(settings['features']).parent / 'provenance.json'
    log.note('p0', 'feature_provenance', str(provenance_path))
    provenance = json.loads(provenance_path.read_text())
    radiomics_source = read(provenance['reuse_radiomics'], 'reused_radiomics').set_index('case_id').sort_index()
    radiomics_columns = [column for column in features if column.startswith('original_')]
    current = features.set_index('case_id').sort_index()
    check('radiomics_reuse', len(radiomics_columns) == 107 and
          current[radiomics_columns].equals(radiomics_source[radiomics_columns]), 'same 107 radiomics values for all models')
    crop = read(Path(provenance['base_dir']) / 'crop_window.csv', 'crop_window')
    check('crop_dimensions', crop[['cropped_shape_x', 'cropped_shape_y', 'cropped_shape_z']].eq([160, 160, 32]).all().all(),
          'recorded crop dimensions 160, 160, 32; DL resize is a subsequent step')
    stage1_dir = Path(stage2_settings['fold_checkpoints'])
    epochs = read(stage1_dir / 'gated_fold_best_epochs.csv', 'stage1_epochs')
    for key in ('features', 'fold_assignment'):
        check(f'stage1_{key}_hash', epochs[f'{key}_sha256'].eq(stage2_settings[f'{key}_sha256']).all(),
              'all five checkpoint records vs stage2 settings')
    for fold in range(1, 6):
        log.note('p0_checkpoint_current', f'gated fold {fold}', str(stage1_dir / f'fold_{fold}_best_model.pth'))
        log.note('p0_checkpoint_current', f'DL fold {fold}', str(Path(stage2_settings['fold_assignment']).parent / str(fold) / 'best_model.pth'))
    checks.append({'check': 'fold_checkpoint_historical_hashes', 'status': 'UNVERIFIED',
                   'detail': 'historical records bind paths, features and folds, not checkpoint bytes; current hashes recorded'})
    proposed_source = next(source for source in spec['test']['sources'] if source['name'] == spec['test']['proposed'])
    refit = read(Path(proposed_source['path']).parent / 'stage2_settings.csv', 'refit_stage2_settings').iloc[0]
    check('refit_checkpoint', Path(refit.checkpoint).resolve() == (stage1_dir / 'refit_model.pth').resolve()
          and file_sha256(refit.checkpoint) == refit.checkpoint_sha256, 'final gated refit path and recorded SHA256')
    log.note('p0', 'refit_checkpoint', refit.checkpoint)
    check('refit_features', refit.features_sha256 == stage2_settings.features_sha256,
          'refit and development features SHA256')
    check('refit_stage2_candidate', refit.stage2_input == 'penultimate_radiomics' and refit.anchor_c == 0.001,
          'penultimate_radiomics, HeadAnchored C=0.001')
    for tag, path in (('stage2', stage2_settings['banks']), ('DL', settings['embedding_banks'])):
        log.note('p0', f'{tag}_banks', str(path))
        with np.load(path, allow_pickle=False) as bank:
            check(f'{tag}_bank_case_order', list(bank['case_ids']) == list(features.loc[features.data_source == 'train', 'case_id']),
                  'development case order')
        provenance_path = Path(path).parent / 'provenance.json'
        if provenance_path.exists():
            log.note('p0', f'{tag}_bank_provenance', str(provenance_path))
            provenance = json.loads(provenance_path.read_text())
            check(f'{tag}_bank_hash', provenance['banks_sha256'] == file_sha256(path), 'bank provenance SHA256')
        else:
            checks.append({'check': f'{tag}_bank_provenance', 'status': 'UNVERIFIED',
                           'detail': 'no historical sidecar; current checkpoint hashes do not prove bank origin'})

    probabilities = read(evaluation / 'development_probabilities.csv', 'four_model_probabilities')
    head = read(stage1_dir / 'development_probabilities.csv', 'stage1_probabilities')
    dl = read(settings['dl_probs'], 'DL_probabilities').drop(columns='true_label').rename(columns={'true_label_str': 'true_label'})
    for tag, frame in (('four_models', probabilities), ('stage1', head), ('DL', dl)):
        indexed = frame.set_index('case_id').sort_index()
        check(f'{tag}_cases_labels_folds', indexed.index.is_unique and indexed.index.equals(dev.index)
              and indexed.true_label.equals(dev.severity) and indexed.fold.equals(assigned.fold),
              '322 cases, true labels and classification fold assignment')

    names = {source['name'] for source in spec['test']['sources'] if source.get('comparison', True)}
    collect_development(development, names, str(output_dir / 'development'), log)
    final_folds = pd.read_csv(output_dir / 'development' / 'fold_metrics.csv').set_index(['model', 'fold'])
    pairs = [(name, probabilities, prefix) for name, prefix in (
        ('Radiomics-only', 'radiomics_'), ('Deep-learning-only', 'dl_'),
        ('Ensemble', 'ensemble_'), ('Concatenation fusion', 'concat_'))]
    pairs.append(('Gated fusion-MLP', head, 'GatedEndToEnd_'))
    for name, frame, prefix in pairs:
        deltas = []
        for fold, group in frame.groupby('fold'):
            labels = group.true_label.map(dict(zip(CLASS_LABELS, range(3)))).to_numpy(dtype=int)
            proba = group[[f'{prefix}proba_{label}' for label in CLASS_LABELS]].to_numpy(dtype=float)
            computed = metrics_from_predictions(labels, proba)['overall']
            deltas.extend(abs(computed[metric] - final_folds.at[(name, fold), metric]) for metric in METRICS)
        check(f'{name}_metrics_from_saved_probabilities', max(deltas) < 1e-12, f'max_abs_delta={max(deltas):.3g}')
    checks.append({'check': 'proposed_probabilities', 'status': 'UNVERIFIED',
                   'detail': '634-candidate run saved fold metrics, not candidate probabilities; no refit in P0'})

    tables = load_sources(parse_manifest(spec['test'])['specs'])
    for source, table in zip(spec['test']['sources'], tables):
        log.note('p0_test_saved', table.name, source['path'])
        expected = test.copy()
        # GT 팔의 일련번호는 예측 팔과 달라도 같은 연구번호끼리 대응한다.
        expected.index = expected.index.str.split('_').str[0]
        actual = pd.Series([CLASS_LABELS[i] for i in table.y_true],
                           index=pd.Index(table.case_ids).str.split('_').str[0], name='severity').sort_index()
        check(f'{table.name}_test_cases_labels', actual.equals(expected.severity.sort_index()), '83 study IDs and labels')
    test_summary = pd.DataFrame([
        {'model': table.name, **{f'{key}_mean': value for key, value in metrics_from_predictions(table.y_true, table.y_proba)['overall'].items()}}
        for table in tables if table.name in names])
    write_csv(criteria_margins(test_summary, spec['test']['proposed']), str(output_dir / 'test_criteria.csv'))

    cohort = read(cohort_path, 'cohort')[['patient_id', 'severity', 'split']]
    log.note('p0', 'CRF', str(crf_path))
    first = pd.read_csv(crf_path, nrows=0).columns[0]
    crf = pd.read_csv(crf_path, usecols=[first, '환자번호'], dtype=str).rename(columns={first: 'patient_id', '환자번호': 'patient_key'})
    crf = crf.dropna(subset=['patient_id'])
    cohort = cohort.merge(crf, on='patient_id', how='left', validate='one_to_one')
    if cohort.patient_key.isna().any():
        raise ValueError('코호트의 병원등록번호가 누락되어 중복 감사를 할 수 없다')
    cohort.patient_key = cohort.patient_key.str.strip()
    if cohort.patient_key.eq('').any():
        raise ValueError('빈 병원등록번호로 중복을 집계할 수 없다')
    study = features.assign(patient_id=features.case_id.str.split('_').str[0]).set_index('patient_id').sort_index()
    reference = cohort.set_index('patient_id').sort_index()
    check('cohort_features_split_labels', study.index.is_unique and study.index.equals(reference.index)
          and study.severity.equals(reference.severity) and study.data_source.equals(reference['split']),
          'CRF-linked cohort vs feature cohort')
    overlap = patient_overlap_counts(cohort, assignment)
    write_csv(overlap, str(output_dir / 'patient_overlap_counts.csv'))
    write_csv(pd.DataFrame(checks), str(output_dir / 'checks.csv'))
    write_csv(log.frame(datetime.datetime.now().isoformat(timespec='seconds')), str(output_dir / 'sources.csv'))
    failed = [row['check'] for row in checks if row['status'] == 'FAIL']
    if failed:
        raise ValueError(f'P0 검증 실패: {failed}')
    print(overlap.to_string(index=False))
    print(f"P0 파일 대조 통과. 미확인 항목 {sum(row['status'] == 'UNVERIFIED' for row in checks)}개는 checks.csv 참조.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', default='results/manifest.json')
    parser.add_argument('--output-root', required=True, help='기존 test/development 와 다른 감사 산출 디렉토리')
    parser.add_argument('--cohort', default='data/datasets/Dataset004_mix_KUDH0467rm/mask_source.csv')
    parser.add_argument('--crf', default='data/AS_CRF.csv')
    args = parser.parse_args()
    with open(args.manifest, encoding='utf-8') as handle:
        manifest = json.load(handle)
    for name, spec in manifest.items():
        audit(spec, Path(args.output_root) / name, args.cohort, args.crf, args.manifest)


if __name__ == '__main__':
    main()
