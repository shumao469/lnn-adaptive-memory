from pathlib import Path
from datetime import datetime,timezone
import os,time,sys,hashlib,traceback,json,threading,ctypes
ROOT=Path(__file__).resolve().parent
os.chdir(ROOT)
sys.dont_write_bytecode=True
if os.name=='nt':
    ctypes.windll.kernel32.SetPriorityClass(ctypes.windll.kernel32.GetCurrentProcess(),0x4000)
for var in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
    os.environ[var]='1'
os.environ['TEMP']=os.environ['TMP']=str(ROOT.parent/'tmp')
os.environ['TORCHINDUCTOR_CACHE_DIR']=str(ROOT/'torch_cache')
src=Path(os.environ['LNN_CART_SOURCE'])
sys.path.insert(1,str(src))
start=time.monotonic()
def now():return datetime.now().astimezone().isoformat()
def save(name,d):
    p=ROOT/name
    tmp=ROOT/(name+'.tmp')
    tmp.write_text(json.dumps(d,indent=2,ensure_ascii=False,allow_nan=False)+'\n',encoding='utf8')
    for _ in range(250):
        try:os.replace(tmp,p);return
        except PermissionError:time.sleep(.08)
    raise PermissionError(str(p))
def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def status(stage,done,total,detail,eta_s=None,state='running',**kw):
    save('status.json',dict(stage=stage,done=done,total=total,state=state,updated=now(),eta_s=eta_s,
         elapsed_s=round(time.monotonic()-start,2),detail=detail,pid=os.getpid(),**kw))
def pulse():
    while not stop.is_set():
        status('preflight',0,1,phase[0])
        stop.wait(10)
stop=threading.Event()
phase=['正在载入仿真与训练环境']
th=threading.Thread(target=pulse,daemon=True)
th.start()
try:
    import torch,numpy as np
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    phase[0]='核对倒立摆、观测器与 Kalman 接口'
    import mujoco,scipy
    import cartpole_kalman_validation as env
    import cartpole_neural_train as teacher
    import nc_robots as robot
    import model,analysis
    phase[0]='准备新场景预设方案'
    while not (ROOT/'READY').exists():
        if time.monotonic()-start>1200:raise TimeoutError('not armed')
        time.sleep(1)
    if sha(ROOT/'study.py')!=(ROOT/'READY').read_text(encoding='utf-8-sig').strip():raise ValueError('script changed')
    stop.set()
    th.join()
    exec(compile((ROOT/'study.py').read_text(encoding='utf-8-sig'),'study.py','exec'))
except BaseException as e:
    stop.set()
    th.join()
    save('error.json',dict(error=str(e),traceback=traceback.format_exc()))
    status('failed',0,1,str(e),state='failed')
    raise

