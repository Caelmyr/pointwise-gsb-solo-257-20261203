#!/usr/bin/env python3
"""Drive the local SpinRaster workbench over its HTTP API.

Idempotent: uploads are content-addressed, runs are fingerprint-addressed and
findings are name-addressed, so re-running returns the same records.
"""
import json
import sys
import urllib.request
import uuid
from pathlib import Path

BASE = 'http://127.0.0.1:20660'
INPUT = Path('/workspace/data/bandwidth-insert-inputs')
OUT = Path('/workspace/c07-analysis')
EVID = OUT / 'evidence'
EVID.mkdir(parents=True, exist_ok=True)

FILES = ['c07-r14-b60.zip', 'c07-r14-b180.zip', 'c07-r29-b60.zip', 'c07-r29-b180.zip',
         'gel-s17.zip', 'gel-s26.zip', 'gel-s41.zip']


def http_json(method, path, payload=None):
    data = None
    headers = {}
    if payload is not None:
        data = json.dumps(payload, ensure_ascii=False).encode('utf-8')
        headers['Content-Type'] = 'application/json'
    req = urllib.request.Request(BASE + path, data=data, headers=headers, method=method)
    with urllib.request.urlopen(req, timeout=180) as resp:
        return json.loads(resp.read().decode('utf-8'))


def upload(path: Path):
    boundary = '----c07boundary' + uuid.uuid4().hex
    raw = path.read_bytes()
    body = b''
    body += f'--{boundary}\r\n'.encode()
    body += (f'Content-Disposition: form-data; name="file"; filename="{path.name}"\r\n'
             'Content-Type: application/zip\r\n\r\n').encode()
    body += raw + b'\r\n'
    body += f'--{boundary}--\r\n'.encode()
    req = urllib.request.Request(BASE + '/api/captures', data=body,
                                 headers={'Content-Type': f'multipart/form-data; boundary={boundary}'},
                                 method='POST')
    with urllib.request.urlopen(req, timeout=180) as resp:
        return json.loads(resp.read().decode('utf-8'))['source']


def measure(operation, source_id, return_id=None, options=None, tag=''):
    payload = {'operation': operation, 'source_id': source_id, 'options': options or {}}
    if return_id:
        payload['return_id'] = return_id
    out = http_json('POST', '/api/measure', payload)['measurement']
    print(f'  run {tag:14s} {operation:16s} -> {out["id"]}')
    return out['id']


def save_finding(result_id, title, note, tag):
    if len(note) > 1200:
        raise SystemExit(f'note for {tag} too long: {len(note)}')
    if len(title) > 120:
        raise SystemExit(f'title for {tag} too long: {len(title)}')
    out = http_json('POST', '/api/findings',
                    {'result_id': result_id, 'title': title, 'note': note})['finding']
    print(f'  finding {tag:10s} -> {out["id"]}  ({title[:40]})')
    return out['id']


def reproduce(fid):
    out = http_json('POST', f'/api/findings/{fid}/reproduce')
    return {'verified': out.get('verified'), 'fingerprint': out.get('fingerprint')}


def download_evidence(fid, dest):
    req = urllib.request.Request(BASE + f'/api/findings/{fid}/evidence.zip')
    with urllib.request.urlopen(req, timeout=180) as resp:
        dest.write_bytes(resp.read())


def main():
    records = {'base': BASE, 'uploads': {}, 'runs': {}, 'findings': {}}

    print('UPLOADS')
    for name in FILES:
        src = upload(INPUT / name)
        records['uploads'][name] = {'id': src['id'], 'sha256': src['sha256'],
                                    'visit': src.get('visit'), 'newly_stored': src.get('newly_stored')}
        print(f'  {name:18s} -> {src["id"]}  newly={src.get("newly_stored")} visit={src.get("visit")}')

    sid = {n: records['uploads'][n]['id'] for n in FILES}
    R = records['runs']
    print('MEASUREMENTS')
    R['bw_r14'] = measure('read-bandwidth', sid['c07-r14-b60.zip'], sid['c07-r14-b180.zip'], {}, 'bw_r14')
    R['bw_r29'] = measure('read-bandwidth', sid['c07-r29-b60.zip'], sid['c07-r29-b180.zip'], {}, 'bw_r29')
    R['cnr_r14_b60'] = measure('contrast', sid['c07-r14-b60.zip'], options={}, tag='cnr_r14_b60')
    R['cnr_r14_b180'] = measure('contrast', sid['c07-r14-b180.zip'], options={}, tag='cnr_r14_b180')
    R['cnr_r29_b60'] = measure('contrast', sid['c07-r29-b60.zip'], options={}, tag='cnr_r29_b60')
    R['cnr_r29_b180'] = measure('contrast', sid['c07-r29-b180.zip'], options={}, tag='cnr_r29_b180')
    R['survey_r14_b60'] = measure('survey-markers', sid['c07-r14-b60.zip'], options={}, tag='surv_r14_b60')
    R['survey_r14_b180'] = measure('survey-markers', sid['c07-r14-b180.zip'], options={}, tag='surv_r14_b180')
    R['survey_r29_b60'] = measure('survey-markers', sid['c07-r29-b60.zip'], options={}, tag='surv_r29_b60')
    R['survey_r29_b180'] = measure('survey-markers', sid['c07-r29-b180.zip'], options={}, tag='surv_r29_b180')
    R['gel_s17_e0'] = measure('contrast', sid['gel-s17.zip'], options={'echo': 0}, tag='gel_s17_e0')
    R['gel_s17_e1'] = measure('contrast', sid['gel-s17.zip'], options={'echo': 1}, tag='gel_s17_e1')
    R['gel_s26_e0'] = measure('contrast', sid['gel-s26.zip'], options={'echo': 0}, tag='gel_s26_e0')
    R['gel_s26_e1'] = measure('contrast', sid['gel-s26.zip'], options={'echo': 1}, tag='gel_s26_e1')
    R['gel_s41_e0'] = measure('contrast', sid['gel-s41.zip'], options={}, tag='gel_s41_e0')

    ID14_60 = sid['c07-r14-b60.zip']
    ID14_180 = sid['c07-r14-b180.zip']
    ID29_60 = sid['c07-r29-b60.zip']
    ID29_180 = sid['c07-r29-b180.zip']
    ID17 = sid['gel-s17.zip']
    ID26 = sid['gel-s26.zip']
    ID41 = sid['gel-s41.zip']

    notes = {}
    titles = {}
    titles['f1'] = 'C07-r14 60↔180带宽联读：L强R弱，定位课选定180档达标'
    notes['f1'] = (
        f'实际来源(以ZIP内接收头phantom/visit为准)：c07-r14-b60.zip {ID14_60}（头visit=c07-r14-b60，BW60Hz/px，zip sha '
        f'600506b90551619b27084644db7f790a0ece28e720851ee0b55491865769dc5a）与 c07-r14-b180.zip {ID14_180}（BW180，'
        f'sha c98a40d1eea28162b7294d8544045c7a6ab4ad3c082226629c3cdf55160f762a）；本finding绑定read-bandwidth联读run，'
        '含两档CNR与两档标记候选峰检测层。归属推回：工卡L物理(27.5,19.0)mm带符号频偏+150Hz、R(32.5,19.0)为−150Hz，'
        '像移=频偏/档位带宽(mm=格)，180档预测表观中心L=28.33、R=31.67，实测自由峰位28.31/31.67吻合，符号约定确认。'
        '按工卡σ=0.77mm圆对称高斯+局部平面背景、拟合窗行[14,25)列[24,37)的默认复原实分量，接收单位信号：L≈1.05、R≈0.80'
        '（L/R≈1.31，拟合SE≈0.017）；用同一正规模型在原接收k空间精估 L≈1.01、R≈0.76（残差=注入噪声底）。强弱关系：L强于R。'
        '逐档自身原接收重验：180档两峰分离3.33mm≈4.3σ，两枚幅度均远大于误差，可独立点名→r14定位课选180档，达标；'
        '60档两标记像移±2.5后恰重合于(30,19)，只剩单团(窗拟合合计≈1.79、k空间≈1.76)，设计矩阵两标记列重合，不能独立分名。'
        '60档改供低对比CNR用途，见CNR选型finding；可用Reproduce与evidence.zip核原件复算。')

    titles['f2'] = 'C07-r29 60↔180带宽联读：R强L弱，定位课选定180档；b60与r14字节同源'
    notes['f2'] = (
        f'实际来源：c07-r29-b60.zip {ID29_60}（头visit=c07-r29-b60，BW60，sha c2e1505bb46ea7feaff137bcff564aba1198615e02d711db416c631d14481a82）'
        f'与 c07-r29-b180.zip {ID29_180}（BW180，sha 9d0c4ad2378ed67b720a1d0c4daff638af930b7118ca8ff4ec8445debc8a6729）；'
        '绑定read-bandwidth联读run。出处核查（重要）：c07-r29-b60与c07-r14-b60内original/receive.npy的SHA256完全相同'
        '（8741e3d05e6b30275a01f5104811700fe496780d1ee20ebd4592026e1fe4e88f，含同一噪声场），即60窄档只有同一份原接收被两个'
        'visit标签各存一次；两摆放60图像逐像素相同（单团峰(行19,列30)幅度1.981），窄档不能区分摆放或两枚标记，此归属保留为'
        '“同组联读成立但窄档无独立证据”。180档自身原接收归属：实测峰位28.29/31.67对应L(+150→28.33)、R(−150→31.67)；'
        '窗内高斯+平面拟合 L≈0.67、R≈1.18（L/R≈0.57，SE≈0.017），k空间精估 L≈0.63、R≈1.14；r14−r29差拟合ΔL=+0.376、'
        'ΔR=−0.376（残差仅复数64位量化级），证明两组为同一总强、强弱互换：r29为R强于L。单档重验：180档可独立点名两枚→r29'
        '定位课选180档，达标；60档重合单团且与r14同源，不供定位点名，仅作低对比档证据且不构成第二份独立窄档。')

    titles['f3'] = '低对比课带宽选型：60档CNR2.38达标选用；180档1.60不足，低对比项须另扫60'
    notes['f3'] = (
        '按工卡低对比区信号行[34,39)列[31,36)、背景行[40,44)列[30,37)，默认重建下CNR=(信号均值−背景均值)/背景样本标准差'
        '(ddof=1)，经workbench contrast实测（本finding绑定c07-r14-b60 contrast run，官方ROI均值/标准差收据在result内）：'
        'c07-r14-b60 CNR=2.3833（Δ均值0.02502，背景SD0.01050）≥1.90通过；c07-r29-b60 CNR=2.3833（receive字节与r14-b60相同，'
        '数值一致，非独立第二证据）；c07-r14-b180 CNR=1.6043（Δ0.03121，背景SD0.01946）<1.90不通过；c07-r29-b180 CNR=1.6043'
        '（与r14-b180同背景同噪声，仅标记强弱互换）。选型与各档凭据：定位课逐组须独立点名两枚→两组均选180 Hz/pixel（见f1/f2）；'
        '低对比课凝胶点CNR门槛1.90→选60 Hz/pixel（2.38达标，180仅1.60）。接收机进教室只能定一个带宽：若当次先上定位(180)，'
        '低对比课必须在60档另扫一次；若先上低对比(60)，定位两枚点名须在180档另扫。两实档来源与证据均已留存，不得用单档兼顾两课。'
        '凝胶回件s17/s26/s41的保留率核验见各自finding。')

    titles['f4'] = '凝胶回件gel-s17：增益校正后53/10ms保留率0.889≥0.75，CNR达标→确认低对比用途'
    notes['f4'] = (
        f'实际来源 gel-s17.zip {ID17}（zip sha 87fe6b2f7a1e4442d5af52b503677a2358015c7649cbc5f76cda600ebe9ba8a5），'
        '接收头echo_seconds=[0.010,0.053]即10ms与53ms两个实测回波，按实际时间标识读取；凝胶[34,39)×[31,36)、稳定参照'
        '[24,29)×[39,44)、独立空白[30,35)×[39,44)三区各25像素且重建支撑全满，参照净幅度为正。严格按工卡校正：每时刻先'
        'G−B、R−B，再q=(G−B)/(R−B)，保留率=q53/q10（该比值-of-比值同时消除两回波间接收增益变化）。默认重建幅度均值'
        '(receiver units)：10ms G=0.39711 R=0.48544 B=0.01687，q10=0.81150；53ms G=0.34201 R=0.46664 B=0.01989，'
        'q53=0.72103；校正保留率=0.72103/0.81150=0.8885≥0.75通过（未校正凝胶原幅度比0.861，参照净增益比0.953，漂移小）。'
        'CNR：gel-s17卡式窗口10ms=82.8、53ms=63.8，远超1.90；低对比课程选定60档原档CNR=2.38亦达标（f3）。结论：gel-s17'
        '这份独立回件“原档CNR达标+有效保留率到0.75”两项齐备，确认其低对比用途。本finding绑定echo0 contrast run，echo1 run、'
        '复算脚本与receipt.json存于/workspace/c07-analysis，evidence.zip含原件与全部数值层。')

    titles['f5'] = '凝胶回件gel-s26：回波间增益×1.48，校正后保留率0.575<0.75→实测不足退回'
    notes['f5'] = (
        f'实际来源 gel-s26.zip {ID26}（zip sha 17aa7598c8a87a227fd852ad60b49fe7c6ba7e06d22e772bc826a8346c8ce126），'
        '两回波[0.010,0.053]齐全，三区支撑25/25，参照为正；其10ms回波与gel-s17、gel-s41的唯一回波逐字节相同。本件关卡是'
        '两回波间接收增益变化：53ms参照均值0.48544→0.72227、参照净幅度0.46857→0.69120（净增益比1.475），空白均值'
        '0.01687→0.03108（比1.84）。若直接比凝胶原幅度只得0.35340/0.39711=0.890，会被增益抬升掩盖真实衰减；按工卡用参照与'
        '空白逐时刻校正：q10=(0.39711−0.01687)/(0.48544−0.01687)=0.81150；53ms q53=(0.35340−0.03108)/(0.72227−0.03108)'
        '=0.46633；校正保留率=0.46633/0.81150=0.5746<0.75。判定：实测有效保留率不足，该回件退回（按要求重录/重测），'
        '不得确认低对比用途；其卡式CNR虽高达82.8/62.3也不能抵消保留率否决。定位课结论（180档点名）为C07本体结论，不受本凝胶'
        '回件影响。复算路径同f4。')

    titles['f6'] = '凝胶回件gel-s41：缺53ms有效回波（仅10ms单回波）→挂起待补'
    notes['f6'] = (
        f'实际来源 gel-s41.zip {ID41}（zip sha eb0d7a4b3e8f353fec55b2ed627b9486b37f88f5bc09e06ee9b7cb5c8fcd742f）。'
        '接收数组shape=(1,1,64,64)、echo_seconds=[0.010]，只有一个10ms实测回波，缺少工卡凝胶回件要求的53ms回波；其receive与'
        'gel-s17的echo0切片逐字节相同，说明该包是未录齐双回波的回件。10ms时刻三区可测且充分：G=0.39711、R=0.48544、'
        'B=0.01687，q10=0.81150，参照净幅度为正，卡式CNR=82.8；但保留率定义为53ms比值除以10ms比值，缺任一有效回波即无法'
        '计算有效保留率。按工卡“缺一回波、区域或有效参照均待补”与任务规则“缺有效回波或参照就挂起”，gel-s41判定挂起，不确认'
        '低对比用途，待补齐53ms回波（并核对增益）后按同一ratio-of-ratios复算再签。本批三件处置台账：gel-s17确认（校正保留率'
        '0.889≥0.75）、gel-s26退回（0.575<0.75）、gel-s41挂起（缺53ms回波）；低对比课以合格回件s17证据加60档CNR达标签署，'
        's26/s41留同库记录待退回重测/补件。')

    print('FINDINGS (core six)')
    fid = {}
    for tag in ['f1', 'f2', 'f3', 'f4', 'f5', 'f6']:
        run_key = {'f1': 'bw_r14', 'f2': 'bw_r29', 'f3': 'cnr_r14_b60',
                   'f4': 'gel_s17_e0', 'f5': 'gel_s26_e0', 'f6': 'gel_s41_e0'}[tag]
        fid[tag] = save_finding(R[run_key], titles[tag], notes[tag], tag)
        records['findings'][tag] = {'id': fid[tag], 'title': titles[tag], 'run_id': R[run_key],
                                    'note_len': len(notes[tag])}

    print('REPRODUCE + EVIDENCE')
    for tag, f in fid.items():
        rep = reproduce(f)
        records['findings'][tag]['reproduce'] = rep
        print(f'  {tag} reproduce verified={rep["verified"]}')
        download_evidence(f, EVID / f'{tag}-{f}.zip')
        print(f'  {tag} evidence -> evidence/{tag}-{f}.zip ({(EVID / f"{tag}-{f}.zip").stat().st_size} bytes)')

    # Master ledger finding bound to the r29 bandwidth run
    ledger = (
        'C07任务总台账（SpinRaster Save finding）：①两档实际来源=四个c07 ZIP均已入库（ID见f1/f2与workbench-records.json），'
        '同组60+180联读：r14 L≈1.05>R≈0.80（L强），r29 L≈0.67<R≈1.18（R强），180档按工卡±150Hz带符号偏移与σ0.77点形'
        '可独立点名两枚；60档两标记重合(30,19)成单团且r14/r29的b60接收字节相同，不能分名。②课程选型：定位课两组均选180'
        'Hz/pixel并以该档原接收重验达标；低对比课选60档（CNR2.38≥1.90，180档1.60不达标），两课需不同档，另一个用途须另扫，'
        '各档凭据见f3。③凝胶回件（工卡独立原件，增益校正ratio-of-ratios）：gel-s17校正保留率0.889≥0.75且CNR达标→确认；'
        'gel-s26回波间参照增益×1.47，校正后0.575<0.75→退回；gel-s41缺53ms回波→挂起。④全部run/finding可Reproduce复算，'
        'evidence/*.zip含原件与数值层；完整数值见/workspace/c07-analysis/receipt.json与kspace-fit.json。')
    master_title = 'C07×257 总台账：定位选180达标；低对比选60(CNR2.38)；凝胶s17确认/s26退回/s41挂起'
    if len(ledger) > 1200:
        print(f'  master ledger too long: {len(ledger)}; truncating not allowed -> trim needed')
        raise SystemExit(2)
    master_id = save_finding(R['bw_r29'], master_title, ledger, 'f0-master')
    records['findings']['f0_master'] = {'id': master_id, 'title': master_title, 'run_id': R['bw_r29'],
                                        'note_len': len(ledger)}
    rep = reproduce(master_id)
    records['findings']['f0_master']['reproduce'] = rep
    download_evidence(master_id, EVID / f'f0-master-{master_id}.zip')
    print(f'  master reproduce verified={rep["verified"]} evidence saved')

    (OUT / 'workbench-records.json').write_text(json.dumps(records, ensure_ascii=False, indent=2))
    listing = http_json('GET', '/api/findings?limit=20')
    print('\nFINDINGS LIST:', len(listing['findings']), 'saved')
    for item in listing['findings']:
        print(' ', item['id'], '|', item['operation'], '|', item['title'][:60])
    print('\nrecords written:', OUT / 'workbench-records.json')


if __name__ == '__main__':
    main()
