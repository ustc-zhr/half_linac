#!/usr/bin/env python3
"""Audit HALF numerical regression and independent validation evidence offline.

Does not launch a solver, fit validation data, or connect to PVs. The HTML is a
standalone report of the same JSON findings, not a live control interface.
"""
import argparse
from datetime import datetime, timezone
import html
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
for directory in (ROOT, ROOT / 'scripts'):
    if str(directory) not in sys.path:
        sys.path.insert(0, str(directory))
from repo_bootstrap import ensure_repo_import_path
ensure_repo_import_path(__file__)

from half_linac.src.shared.digital_shadow.real_capture import observation_metadata
from half_linac.src.shared.digital_shadow.session import file_digest
from half_linac.src.shared.machine_profile.loader import load_model_context
from scripts.check_wp2_01_contract import load_json, validate_contract
from scripts.analyze_wp2_01 import evaluate_holdout
from check_digital_shadow_coupled import HANDOFF, BASELINE, check_coupled

BASIS = ROOT / 'docs/DT/physics_validation/handoff-basis.json'
PROTOCOL = ROOT / 'docs/DT/wp2_01/protocol.json'
EMPTY_MANIFEST = ROOT / 'docs/DT/wp2_01/sample-manifest.template.json'
REQUIREMENTS = {'mechanical_datum', 'field_map_registration', 'rf_clock', 'diagnostic_planes'}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def reference(path):
    path = Path(path).resolve()
    return dict(path=str(path), sha256=file_digest(path))


def check_basis(path):
    """Document presence and hash checks do not certify a physical alignment."""
    basis = load_json(path)
    require(basis.get('schema') == 'half_handoff_basis_v1', 'Unsupported handoff evidence schema')
    require(basis['nominal'] == HANDOFF, 'Nominal handoff differs from the accepted numerical baseline')
    require(basis['downstream'] == dict(line='ALL_MAIN', element='C', occurrence=1,
                                      edge='entrance', distance_to_BL01A_m=0.5),
            'Downstream reference differs from the accepted C#1 entrance')
    require(math.isclose(basis['nominal']['native_z_m'] - basis['nominal']['rf_end_z_m'],
                         basis['nominal']['drift_in_impact_m'], abs_tol=1e-12),
            'The native plane must include the tracked RF-exit drift exactly once')
    rows = basis['requirements']
    require(len(rows) == len(REQUIREMENTS) and {row['id'] for row in rows} == REQUIREMENTS,
            'Missing or duplicate physical handoff requirements')
    for row in rows:
        require(row['status'] in ('pending', 'documented', 'deferred'), 'Unsupported evidence status')
        require(isinstance(row['detail'], str) and row['detail'].strip(), 'Missing evidence explanation')
        require(isinstance(row['evidence'], list), 'Evidence references must be a list')
        require(row['status'] != 'documented' or row['evidence'], 'Documented requirement has no evidence')
        for item in row['evidence']:
            source = Path(path).resolve().parent / item['path']
            require(file_digest(source) == item['sha256'], f"Evidence checksum mismatch: {item['path']}")
    return dict(source=reference(path), nominal=basis['nominal'], downstream=basis['downstream'],
                requirements=rows, pending=[row['id'] for row in rows if row['status'] == 'pending'],
                deferred=[row['id'] for row in rows if row['status'] == 'deferred'],
                physical_alignment_status='not_certified')


def diagnostics_catalog():
    context = load_model_context('half')
    metadata = observation_metadata(context)
    rows = []
    for element in context.profile.elements:
        for channel in ('sigx', 'sigy'):
            if not element.channels.get(channel, {}).get('real'):
                continue
            definition = metadata['width_definitions'].get(element.id,
                dict(definition='unknown', source='Not confirmed'))
            rows.append(dict(key=f'{element.id}/{channel}', unit=metadata['unit'],
                model_definition='population_rms', measured_definition=definition['definition'],
                source=definition.get('source', ''), direct_accuracy_residual=False))
    return dict(scalars=rows,
        raw_images=dict(definition='image_roi_projection_rms', unit='mm',
            requirements=['frozen geometry/ROI/background and processing', 'saturation/edge/resolution gates',
                          'PSF and uncertainty', 'matched machine state and source timestamps'],
            comparison='Use matched image/particle observation rules; full-plane particle RMS is not automatically ROI RMS'),
        source=reference(ROOT / 'configs/machines/half/apps/digital_shadow.json'))


def protocol_readiness(protocol_path, manifest_path):
    protocol, manifest = load_json(protocol_path), load_json(manifest_path)
    validate_contract(protocol, manifest)
    registered = {p['point_id']: p['group'] for p in protocol['scan']['points']}
    supplied = {sample['point_id'] for sample in manifest['samples']}
    missing_fields = []

    def pending(value, name):
        if value is None:
            missing_fields.append(name)
        elif isinstance(value, dict):
            for key, item in value.items():
                pending(item, f'{name}.{key}')

    pending(protocol['confirmations'], 'confirmations')
    for key in ('center_k1_m2', 'half_width_k1_m2', 'execution_order'):
        pending(protocol['scan'][key], 'scan.' + key)
    return dict(protocol=reference(protocol_path), manifest=reference(manifest_path),
        protocol_sha256=protocol['protocol_sha256'], protocol_status=protocol['status'],
        data_origin=manifest['data_origin'], session_id=manifest['session_id'],
        groups={group: dict(required=sum(g == group for g in registered.values()),
                           supplied=sum(registered[point] == group for point in supplied),
                           missing=[point for point, g in registered.items() if g == group and point not in supplied])
                for group in ('calibration', 'validation')},
        missing_confirmations=missing_fields,
        evidence_status='not_evaluated',
        note='Sample counts describe the manifest only; evidence validity requires a frozen fit and evaluate.')


def audit(*, basis=BASIS, protocol=PROTOCOL, manifest=EMPTY_MANIFEST, frozen=None,
          p0_run=None, p1_run=None, reference_dir=None, include_local_validation=False):
    binding = check_basis(basis)
    require(include_local_validation or frozen is None,
            'Local validation is deferred; use --include-local-validation to evaluate a frozen fit')
    readiness = protocol_readiness(protocol, manifest) if include_local_validation else None
    numerical = dict(status='not_supplied', scope='P0 / L01B +1% simulation regression')
    supplied = (p0_run, p1_run, reference_dir)
    require(not any(supplied) or all(supplied), 'Supply P0, P1 and reference directory together')
    if all(supplied):
        numerical = {**numerical, **check_coupled(Path(p0_run), Path(p1_run), Path(reference_dir))}
        # Record entrypoint artifacts in addition to the checks performed on the
        # archived particles, native WATCH outputs, input decks and snapshots.
        numerical['sources'] = [reference(BASELINE)]
        for name in ('p0', 'p1'):
            run = Path(numerical[name].get('coupled_run_dir', numerical[name]['run_dir']))
            numerical['sources'].append(reference(run / 'manifest.json'))
    holdout = dict(analysis_status='not_supplied' if include_local_validation else 'deferred',
                   physics_status='insufficient_evidence',
                   reason='Local validation is opt-in; this audit never fits holdout data')
    if frozen is not None:
        holdout = evaluate_holdout(protocol, manifest, frozen)
        holdout['frozen_source'] = reference(frozen)
    blockers = ['handoff:' + name for name in binding['pending']]
    if include_local_validation:
        blockers += ['wp2:' + field for field in readiness['missing_confirmations']]
        blockers += list(holdout.get('physics_blockers', ['independent_holdout_not_evaluated']))
        if readiness['data_origin'] == 'synthetic':
            blockers.append('synthetic_data_is_not_machine_validation')
    # The current WP2 evaluator explicitly accounts for only part of the error
    # budget; a numerical regression or a documented drawing cannot override it.
    if not blockers:
        blockers.append('independent_physics_acceptance_not_certified')
    return dict(schema='half_vm_dt_physics_audit_v1', created_at=datetime.now(timezone.utc).isoformat(),
        audit_status='complete', numerical=numerical, handoff=binding, diagnostics=diagnostics_catalog(),
        protocol=readiness, holdout=holdout, physics_status='insufficient_evidence',
        deferred=['handoff:' + name for name in binding['deferred']] +
                 ([] if include_local_validation else ['local_validation']),
        physics_blockers=list(dict.fromkeys(blockers)),
        implementation={name: file_digest(ROOT / name) for name in (
            'scripts/check_vm_dt_physics.py', 'scripts/check_digital_shadow_coupled.py',
            'scripts/check_digital_shadow_p0.py', 'scripts/analyze_wp2_01.py',
            'scripts/wp2_01_evidence.py', 'scripts/check_wp2_01_contract.py',
            'src/shared/digital_shadow/real_capture.py')},
        scope='Offline artifact verification. No solver, fitting, PV reads or machine writes.')


def table(headers, rows):
    def cell(value):
        return html.escape(str(value))
    return '<div class="scroll"><table><thead><tr>' + ''.join(f'<th>{cell(h)}</th>' for h in headers) + \
        '</tr></thead><tbody>' + ''.join('<tr>' + ''.join(f'<td>{cell(v)}</td>' for v in row) + '</tr>'
                                       for row in rows) + '</tbody></table></div>'


def render_figures(report, directory):
    """Scientific plots from verified report values; saved as standalone SVG."""
    from matplotlib.figure import Figure
    numerical, holdout = report['numerical'], report['holdout']
    if numerical['status'] != 'not_supplied':
        fig = Figure(figsize=(10, 4), layout='constrained')
        for plane, ax in zip('xy', fig.subplots(1, 2)):
            for name in ('p0', 'p1'):
                records = numerical[name]['screen_residuals']
                if name == 'p0':
                    records = [dict(key=f"{r['screen']}/sig{r['axis']}", rms_mm=r['shadow_rms_mm']) for r in records]
                rows = [r for r in records if r['key'].endswith('sig' + plane)]
                ax.plot([r['key'].split('/')[0] for r in rows], [r['rms_mm'] for r in rows],
                        '.-' if name == 'p0' else 'x--', label=name.upper())
            ax.set(title=f'{plane.upper()} · simulation working points', ylabel='Particle RMS (mm)')
            ax.tick_params(axis='x', rotation=60, labelsize=8)
            ax.legend()
            ax.grid(alpha=.2)
        fig.savefig(directory / 'working-points.svg')
        fig.savefig(directory / 'working-points.png', dpi=150)
    if holdout.get('metrics'):
        fig = Figure(figsize=(10, 4), layout='constrained')
        rows = sorted(holdout['points'].values(), key=lambda r: r['readback_k1_m2'])
        for plane, ax in zip('xy', fig.subplots(1, 2)):
            x = [r['readback_k1_m2'] for r in rows]
            values = [r['planes'][plane] for r in rows]
            ax.plot(x, [r['predicted_mm'] for r in values], '.-', label='Frozen model')
            ax.errorbar(x, [r['measured_mm'] for r in values],
                        yerr=[r['u_frame_repeatability_mm'] for r in values], fmt='x',
                        label='Held-out image RMS ± repeatability')
            ax.set(title=f"{plane.upper()} · {holdout['data_origin']} holdout", xlabel='QT02 K1 (1/m²)', ylabel='RMS (mm)')
            ax.legend(fontsize=8)
            ax.grid(alpha=.2)
        fig.savefig(directory / 'holdout.svg')
        fig.savefig(directory / 'holdout.png', dpi=150)


def blocker_label(code):
    return {
        'handoff:mechanical_datum': '交接机械偏移（当前忽略，沿用零额外漂移）',
        'handoff:field_map_registration': '末端场图与法兰的机械偏移对应',
        'handoff:rf_clock': '模拟与真实机器的 RF 相位对齐',
        'local_validation': '局部扫描、标定与留出验证',
        'handoff:diagnostic_planes': '诊断有效测量面及标定待确认',
        'wp2:confirmations.energy_source': 'QT02 入口能量的独立来源与不确定度待确认',
        'wp2:confirmations.entrance_moments_basis': '入口束流采用独立测量或标定拟合，尚待确认',
        'wp2:confirmations.site_thresholds': '现场质量、时间配对与稳定性阈值尚未冻结',
        'wp2:scan.center_k1_m2': '扫描中心待确认',
        'wp2:scan.half_width_k1_m2': '扫描半宽待确认',
        'wp2:scan.execution_order': '采集顺序及磁滞流程待确认',
        'offline_draft': '验证协议仍为离线草案',
        'systematic_uncertainty_incomplete': '系统误差传播尚未覆盖完整',
        'image_evidence_unverified': '原始图像的独立现场证据未核实',
        'holdout_incomplete': '留出点有效证据不完整',
        'independent_holdout_not_evaluated': '尚未提供冻结标定与独立留出数据',
        'synthetic_data_is_not_machine_validation': '本次留出数据为合成示例，仅验证分析流程',
        'independent_physics_acceptance_not_certified': '独立物理验收尚未完成',
    }.get(code, code)


def render_html(report):
    """No remote assets, scripts or unescaped archive-supplied HTML."""
    esc = html.escape
    numerical, holdout = report['numerical'], report['holdout']
    labels = dict(passed='通过', failed='未通过', complete='完成', not_supplied='未提供',
                  insufficient_evidence='证据不足', valid='有效', verified='已核验', unverified='未核验', deferred='暂不纳入', pending='待核定', documented='资料已提供')
    body = '<h1>VM / DT 物理验证证据</h1><p>' + esc(report['created_at']) + ' · 离线归档核验</p>'
    body += '<div class="cards">'
    for title, value in [('数值回归', numerical['status']), ('留出分析', holdout['analysis_status']),
                         ('物理精度', report['physics_status'])]:
        body += f'<div class="card"><small>{esc(title)}</small><strong>{esc(labels.get(value, value))}</strong></div>'
    body += '</div><p>数值回归检验冻结模型的一致性。独立预测精度需要实测数据、完整误差预算与物理基准。</p>'
    body += '<h2>多工况数值回归</h2>'
    if numerical['status'] != 'not_supplied':
        body += table(['工况', '入口粒子', '末端粒子', '参考动量 MeV/c', '最大 RMS 残差 mm'], [
            [name.upper(), numerical[name]['entrance_particles'], numerical[name]['end_particles'],
             f"{numerical[name]['entrance_reference_p_mev_c']:.8g}",
             f"{numerical[name]['max_abs_screen_residual_mm']:.4g}"] for name in ('p0', 'p1')])
        body += '<p>L01B +1% 动量响应：' + esc(f"{numerical['reference_momentum_increase_mev_c']:+.8g} MeV/c") + '</p>'
        largest = numerical['largest_rms_change']
        body += '<p>最大束斑响应：' + esc(f"{largest['key']}，P1 − P0 = {largest['probe_minus_nominal_mm']:+.7g} mm") + '</p>'
        body += '<img src="working-points.svg" alt="P0 与 P1 横纵 RMS 随屏幕位置变化"><details><summary>逐屏 P1 数值回归</summary>'
        body += table(['屏幕 / 平面', 'P1 RMS mm', '冻结参考 mm', '残差 mm'], [
            [r['key'], f"{r['rms_mm']:.7g}", f"{r['reference_mm']:.7g}", f"{r['residual_mm']:.3g}"]
            for r in numerical['p1']['screen_residuals']]) + '</details>'
    else:
        body += '<p>尚未提供 P0/P1 原始归档，未执行数值复验。</p>'
    body += '<h2>交接基准</h2><p>第 264 面，z = 9.2994809 m → C#1 entrance；名义额外漂移 0 mm。当前忽略交接机械偏移，保持 IMPACT-T 输出位置；不纳入项单独列示。</p>'
    body += table(['证据项', '状态', '所需证据'], [[r['id'], labels[r['status']], r['detail']]
                                                for r in report['handoff']['requirements']])
    body += '<h2>诊断定义</h2>'
    body += table(['诊断', '单位', '模型定义', '实测标量定义', '可直接计算精度残差'], [
        [r['key'], r['unit'], r['model_definition'], r['measured_definition'], '否']
        for r in report['diagnostics']['scalars']])
    body += '<p>现场屏幕输出按高斯拟合 σ 记录；模拟现有粒子 RMS 保留原定义，比较前需统一拟合方法。</p>'
    if report['protocol'] is not None:
        origin = report['protocol']['data_origin']
        body += '<h2>独立留出验证</h2><p>数据来源：' + ('合成示例，仅检验分析流程' if origin == 'synthetic' else '已归档，现场来源仍需逐帧核验') + '</p>'
        body += table(['分组', '预注册点', '清单中点数', '缺失点'], [
            [group, value['required'], value['supplied'], ', '.join(value['missing']) or '—']
            for group, value in report['protocol']['groups'].items()])
        body += '<p>清单点数不代表有效帧数。先用标定点冻结模型与分析参数，再评估留出点。</p>'
        if holdout.get('points'):
            body += table(['留出点', '状态', '有效帧', '图像证据', '原因'], [
                [key, labels.get(row['status'], row['status']), row.get('valid_frames', 0),
                 labels.get(row['image_evidence']['status'], row['image_evidence']['status']), row.get('detail', '—')]
                for key, row in holdout['points'].items()])
        if holdout.get('metrics'):
            body += '<img src="holdout.svg" alt="冻结模型与独立留出图像 RMS，误差棒仅表示帧间重复性">'
            body += table(['平面', 'RMSE (mm)', '偏差 (mm)', '|z| ≤ 2 比例（部分误差）'], [
                [plane, f"{v['rmse_mm']:.5g}", f"{v['bias_mm']:.5g}", v['partial_abs_z_le_2_fraction']]
                for plane, v in holdout['metrics'].items()])
    body += '<h2>待完成证据</h2><ul>' + ''.join(f'<li>{esc(blocker_label(item))}</li>' for item in report['physics_blockers']) + '</ul>'
    if report.get('deferred'):
        body += '<h2>本阶段暂不纳入</h2><ul>' + ''.join(
            f'<li>{esc(blocker_label(item))}</li>' for item in report['deferred']) + '</ul>'
    body += '<p>完整逐点结果、来源路径与校验值见同目录 report.json。本报告不连接设备。</p>'
    return '''<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>VM / DT 物理验证证据</title><style>
body{font:16px/1.6 system-ui,sans-serif;margin:0;background:#101720;color:#dce6ed}main{max-width:1120px;margin:auto;padding:24px}
h1{font-size:28px}h2{margin-top:36px;font-size:22px;color:#81d6c4}p,small{color:#b3c3cf}.cards{display:flex;gap:16px;flex-wrap:wrap}
.card{background:#1c2935;padding:18px;border-radius:8px;flex:1;min-width:200px}.card strong{display:block;font-size:20px}
.scroll{overflow-x:auto}table{border-collapse:collapse;width:100%;background:#18222e}th,td{padding:10px 14px;border-bottom:1px solid #344350;text-align:left}
th{color:#97c9e3}td{overflow-wrap:anywhere}li{margin:6px 0}main>p{max-width:950px}img{width:100%;height:auto;background:white;border-radius:6px;margin:16px 0}
summary{cursor:pointer;padding:10px}</style><main>''' + body + '</main></html>'


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--basis', type=Path, default=BASIS)
    parser.add_argument('--protocol', type=Path, default=PROTOCOL)
    parser.add_argument('--manifest', type=Path, default=EMPTY_MANIFEST)
    parser.add_argument('--frozen', type=Path)
    parser.add_argument('--include-local-validation', action='store_true',
                        help='Explicitly include the deferred WP2 local validation workflow')
    parser.add_argument('--p0-run', type=Path)
    parser.add_argument('--p1-run', type=Path)
    parser.add_argument('--reference-dir', type=Path)
    parser.add_argument('--output-dir', type=Path, required=True)
    args = parser.parse_args()
    try:
        report = audit(basis=args.basis, protocol=args.protocol, manifest=args.manifest, frozen=args.frozen,
                       p0_run=args.p0_run, p1_run=args.p1_run, reference_dir=args.reference_dir,
                       include_local_validation=args.include_local_validation)
        args.output_dir.mkdir(parents=True, exist_ok=False)
        (args.output_dir / 'report.json').write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + '\n')
        render_figures(report, args.output_dir)
        (args.output_dir / 'index.html').write_text(render_html(report), encoding='utf-8')
    except (IndexError, KeyError, OSError, RuntimeError, TypeError, ValueError) as error:
        parser.exit(1, f'Physics audit failed: {error}\n')
    print(args.output_dir / 'index.html')
    # Nonzero is intentional: passing numerical regression is not physics acceptance.
    return 3 if report['numerical']['status'] == 'failed' else 2


if __name__ == '__main__':
    raise SystemExit(main())
