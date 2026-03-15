"""
test_bridge.py  — GEOCK-MiroFish bridge test suite
Run from MiroFish/ root: python3 test_bridge.py
All tests use only stdlib + stubs. No network, no Zep, no OpenAI key needed.
"""
import sys, os, types, importlib.util

BASE = os.path.join(os.path.dirname(__file__), 'backend')
sys.path.insert(0, BASE)

# ──────────────────────────────────────────────────────────────────
# Stubs for all external dependencies
# ──────────────────────────────────────────────────────────────────
STUB_MODS = [
    'flask','flask_cors','openai','dotenv',
    'zep_cloud','zep_cloud.client',
    'zep_cloud.external_clients','zep_cloud.external_clients.ontology',
]
for n in STUB_MODS:
    sys.modules[n] = types.ModuleType(n)

sys.modules['dotenv'].load_dotenv = lambda *a, **k: None

# Flask stub — just enough so Blueprint works
class _BP:
    def route(self, *a, **k):
        return lambda f: f
sys.modules['flask'].Blueprint     = lambda *a, **k: _BP()
sys.modules['flask'].request       = types.SimpleNamespace(get_json=lambda **k: {})
sys.modules['flask'].jsonify       = lambda d: d
sys.modules['flask_cors'].CORS     = lambda *a, **k: None

# openai stub
sys.modules['openai'].OpenAI = lambda **k: None

# Config stub
class Config:
    ZEP_API_KEY       = None
    GEOCK_WEIGHTS_DIR = 'geock/weights/'
    LLM_API_KEY       = None
    LLM_BASE_URL      = 'http://localhost'
    LLM_MODEL_NAME    = 'stub'

# TaskManager stub
class _FakeTask:
    class _Status:
        value = 'completed'
    status = _Status()
    result = {'graph_id': 'fake-graph-uuid'}
    error  = None

class _FakeTaskManager:
    def create_task(self, *a, **k): return 'fake-task-id'
    def get_task(self, tid):        return _FakeTask()
    def update_task(self, *a, **k): pass

class _FakeTaskStatus:
    PENDING   = 'pending'
    COMPLETED = 'completed'
    FAILED    = 'failed'

# ProjectManager stub
class _FakeProject:
    project_id = 'proj_test'
class _FakeProjManager:
    @staticmethod
    def create_project(**k):    return _FakeProject()
    @staticmethod
    def update_project(**k):    pass
class _FakeProjStatus:
    GRAPH_COMPLETED = 'graph_completed'

# GraphBuilderService stub
class _FakeGraphBuilder:
    def __init__(self, api_key=None):
        self.task_manager = _FakeTaskManager()
    def build_graph_async(self, text, ontology, graph_name='', **k):
        return 'fake-task-id'

# OntologyGenerator stub
class _FakeOntologyGen:
    def __init__(self, llm_client=None): pass

# LLMClient stub
class _FakeLLMClient:
    def __init__(self, *a, **k): pass

# Build app package hierarchy
PKG_MAP = {
    'app':                               types.ModuleType('app'),
    'app.config':                        types.ModuleType('app.config'),
    'app.utils':                         types.ModuleType('app.utils'),
    'app.utils.logger':                  types.ModuleType('app.utils.logger'),
    'app.utils.llm_client':              types.ModuleType('app.utils.llm_client'),
    'app.models':                        types.ModuleType('app.models'),
    'app.models.task':                   types.ModuleType('app.models.task'),
    'app.models.project':                types.ModuleType('app.models.project'),
    'app.services':                      types.ModuleType('app.services'),
    'app.services.graph_builder':        types.ModuleType('app.services.graph_builder'),
    'app.services.ontology_generator':   types.ModuleType('app.services.ontology_generator'),
    'app.services.simulation_manager':   types.ModuleType('app.services.simulation_manager'),
    'app.services.geock_bridge':         types.ModuleType('app.services.geock_bridge'),
}
for k, v in PKG_MAP.items():
    sys.modules[k] = v

sys.modules['app.config'].Config                          = Config
sys.modules['app.utils.logger'].get_logger                = lambda n: __import__('logging').getLogger(n)
sys.modules['app.utils.llm_client'].LLMClient             = _FakeLLMClient
sys.modules['app.models.task'].TaskManager                = _FakeTaskManager
sys.modules['app.models.task'].TaskStatus                 = _FakeTaskStatus
sys.modules['app.models.project'].ProjectManager         = _FakeProjManager
sys.modules['app.models.project'].ProjectStatus          = _FakeProjStatus
sys.modules['app.services.graph_builder'].GraphBuilderService   = _FakeGraphBuilder
sys.modules['app.services.ontology_generator'].OntologyGenerator = _FakeOntologyGen
sys.modules['app.services.simulation_manager'].SimulationManager = object

# ──────────────────────────────────────────────────────────────────
# Load bridge modules
# ──────────────────────────────────────────────────────────────────
def _load(relpath, modname):
    path = os.path.join(BASE, relpath)
    spec = importlib.util.spec_from_file_location(modname, path)
    mod  = importlib.util.module_from_spec(spec)
    sys.modules[modname] = mod
    spec.loader.exec_module(mod)
    return mod

writer = _load('app/services/geock_bridge/zep_docking_writer.py',
               'app.services.geock_bridge.zep_docking_writer')
runner = _load('app/services/geock_bridge/campaign_runner.py',
               'app.services.geock_bridge.campaign_runner')
discov = _load('app/services/geock_bridge/discovery_simulation.py',
               'app.services.geock_bridge.discovery_simulation')

# ──────────────────────────────────────────────────────────────────
# Test helpers
# ──────────────────────────────────────────────────────────────────
PASS = []; FAIL = []

def run(name, fn):
    try:
        fn()
        PASS.append(name)
        print(f'  ✓ {name}')
    except Exception as e:
        FAIL.append((name, e))
        print(f'  ✗ {name}: {e}')

def make_record(**kw):
    defaults = dict(
        job_id='1atp', receptor_name='CDK2', ligand_name='staurosporine',
        pocket_center=(12.5,-3.2,8.1), box_size=(20.,20.,20.), n_torsions=5,
        top_poses=[writer.PoseRecord(1,-9.1,-9.8,0.35,(12.5,-3.2,8.1),5)],
        best_score=-9.8, best_vina=-9.1, runtime_s=14.3,
        used_attention_vae=True, used_contrastive=True,
    )
    defaults.update(kw)
    return writer.DockingRecord(**defaults)

# ──────────────────────────────────────────────────────────────────
# zep_docking_writer tests
# ──────────────────────────────────────────────────────────────────
print('\n[Phase 1] zep_docking_writer.py')
print('-'*40)

def t_ep_count():
    eps = writer.build_episodes(make_record())
    assert len(eps) >= 6, f"got {len(eps)}"
run('episode count >= 6', t_ep_count)

def t_ep_header():
    eps = writer.build_episodes(make_record())
    assert 'CDK2' in eps[0] and 'staurosporine' in eps[0]
run('header episode has receptor+ligand names', t_ep_header)

def t_ep_score():
    eps = writer.build_episodes(make_record())
    assert '-9.800' in eps[2] or '-9.8' in eps[2], eps[2]
run('score episode contains best_score', t_ep_score)

def t_ep_method_attn():
    eps = writer.build_episodes(make_record(used_attention_vae=True))
    method_ep = eps[-2]
    assert 'torsion' in method_ep or 'attention' in method_ep.lower(), method_ep
run('method episode mentions attention VAE', t_ep_method_attn)

def t_ep_comparison_better():
    eps = writer.build_episodes(make_record(), baseline_score=-8.5)
    assert 'better' in eps[-1], eps[-1]
run('comparison episode says "better" vs weaker baseline', t_ep_comparison_better)

def t_ep_comparison_worse():
    eps = writer.build_episodes(make_record(best_score=-5.0), baseline_score=-8.5)
    assert 'worse' in eps[-1], eps[-1]
run('comparison episode says "worse" vs stronger baseline', t_ep_comparison_worse)

def t_to_dict():
    d = make_record().to_dict()
    assert d['best_score'] == -9.8
    assert d['job_id'] == '1atp'
    assert len(d['top_poses']) == 1
run('DockingRecord.to_dict() correct', t_to_dict)

def t_pose_record():
    p = writer.PoseRecord(2,-8.0,-8.5,0.2,(1.,2.,3.),3)
    assert p.rank==2 and p.vina_score==-8.0
run('PoseRecord fields correct', t_pose_record)

def t_ontology_limits():
    ont = writer.DRUG_DISCOVERY_ONTOLOGY
    assert len(ont['entity_types']) == 10, f"got {len(ont['entity_types'])}"
    assert len(ont['edge_types'])   == 10, f"got {len(ont['edge_types'])}"
run('ontology respects Zep 10/10 limits', t_ontology_limits)

def t_ontology_fallbacks():
    names = {e['name'] for e in writer.DRUG_DISCOVERY_ONTOLOGY['entity_types']}
    assert 'Person' in names and 'Organization' in names
run('ontology has Person+Organization fallbacks', t_ontology_fallbacks)

def t_ontology_core_types():
    names = {e['name'] for e in writer.DRUG_DISCOVERY_ONTOLOGY['entity_types']}
    assert {'Compound','Protein','BindingPocket'} <= names
run('ontology has Compound, Protein, BindingPocket', t_ontology_core_types)

# ──────────────────────────────────────────────────────────────────
# campaign_runner tests
# ──────────────────────────────────────────────────────────────────
print('\n[Phase 2] campaign_runner.py')
print('-'*40)

def t_job_defaults():
    j = runner.DockingJob('j1','r.pdbqt','l.sdf')
    assert j.status == runner.JobStatus.QUEUED
    assert j.n_torsions == 5
    assert j.best_score is None
run('DockingJob defaults', t_job_defaults)

def t_campaign_state_dict():
    s = runner.CampaignState('c1','g1',n_jobs=10)
    d = s.to_dict()
    assert d['status'] == 'created'
    assert d['n_jobs'] == 10
    assert d['progress_pct'] == 0.0
run('CampaignState.to_dict()', t_campaign_state_dict)

def t_stub_job_completes():
    import threading
    j = runner.DockingJob('stub','none','none',seed=123)
    result = runner._run_single_job(j, 'bad_path/', {}, threading.Lock())
    assert result.status == runner.JobStatus.COMPLETED
    assert result.best_score is not None
    assert -14.0 < result.best_score < -2.0
run('stub job completes with plausible score', t_stub_job_completes)

def t_stub_job_different_seeds():
    import threading
    lock = threading.Lock()
    j1 = runner.DockingJob('s1','none','none',seed=1)
    j2 = runner.DockingJob('s2','none','none',seed=99999)
    r1 = runner._run_single_job(j1,'x/',{},lock)
    r2 = runner._run_single_job(j2,'x/',{},lock)
    assert r1.best_score != r2.best_score, "Different seeds should give different scores"
run('different seeds give different stub scores', t_stub_job_different_seeds)

def t_campaign_stop():
    import threading, tempfile, os
    with tempfile.TemporaryDirectory() as td:
        cr = runner.DockingCampaignRunner(weights_dir='x/')
        cr.CAMPAIGNS_DIR = td
        # Manually create a running campaign
        st = runner.CampaignState('c_stop','g1',status=runner.CampaignStatus.RUNNING,n_jobs=5)
        cr._campaigns['c_stop'] = st
        ok = cr.stop_campaign('c_stop')
        assert ok
        assert cr._campaigns['c_stop'].status == runner.CampaignStatus.STOPPED
run('stop_campaign() flags status=STOPPED', t_campaign_stop)

def t_campaign_stop_nonexistent():
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        cr = runner.DockingCampaignRunner()
        cr.CAMPAIGNS_DIR = td
        ok = cr.stop_campaign('does_not_exist')
        assert not ok
run('stop_campaign() returns False for missing campaign', t_campaign_stop_nonexistent)

def t_state_roundtrip():
    import tempfile, os
    with tempfile.TemporaryDirectory() as td:
        cr = runner.DockingCampaignRunner()
        cr.CAMPAIGNS_DIR = td
        st = runner.CampaignState('c_rt','g_rt',n_jobs=3,n_completed=2,
                                   best_score=-9.5,best_job_id='best_job')
        cr._save_state(st)
        loaded = cr._load_state('c_rt')
        assert loaded is not None
        assert loaded.campaign_id == 'c_rt'
        assert loaded.n_completed == 2
        assert abs(loaded.best_score - (-9.5)) < 1e-6
run('CampaignState save/load roundtrip', t_state_roundtrip)

def t_jobs_from_directory():
    import tempfile, os
    with tempfile.TemporaryDirectory() as td:
        rec_dir = os.path.join(td,'rec'); lig_dir = os.path.join(td,'lig')
        os.makedirs(rec_dir); os.makedirs(lig_dir)
        for name in ['1ATP','2XYZ','3ABC']:
            open(os.path.join(rec_dir,f'{name}.pdbqt'),'w').close()
            open(os.path.join(lig_dir,f'{name}.sdf'),'w').close()
        # One unmatched rec
        open(os.path.join(rec_dir,'4DEF.pdbqt'),'w').close()
        jobs = runner.DockingCampaignRunner.jobs_from_directory(rec_dir,lig_dir)
        assert len(jobs) == 3  # only 3 matched
        assert all(j.n_torsions == 5 for j in jobs)
        ids = {j.job_id for j in jobs}
        assert ids == {'1ATP','2XYZ','3ABC'}
run('jobs_from_directory matches 3/4 pairs', t_jobs_from_directory)

# ──────────────────────────────────────────────────────────────────
# discovery_simulation tests
# ──────────────────────────────────────────────────────────────────
print('\n[Phase 3] discovery_simulation.py')
print('-'*40)

rec = make_record()

def t_seed_basic():
    seed = discov.build_seed_text([rec],'CDK2 is overexpressed.')
    assert 'CDK2' in seed and 'staurosporine' in seed and 'GEOCK' in seed
run('build_seed_text has receptor, ligand, GEOCK', t_seed_basic)

def t_seed_stakeholders():
    seed = discov.build_seed_text([rec],'context')
    assert 'Sarah Chen' in seed  # planted stakeholder
run('build_seed_text has planted stakeholders', t_seed_stakeholders)

def t_seed_competitors():
    seed = discov.build_seed_text([rec],'ctx',competing_compounds=['palbociclib','ribociclib'])
    assert 'palbociclib' in seed and 'ribociclib' in seed
run('build_seed_text includes competing compounds', t_seed_competitors)

def t_seed_regulatory():
    seed = discov.build_seed_text([rec],'ctx',regulatory_context='FDA Fast Track likely')
    assert 'FDA Fast Track' in seed
run('build_seed_text includes regulatory context', t_seed_regulatory)

def t_seed_multi_records():
    r2 = make_record(job_id='2xyz',ligand_name='compound_b',best_score=-7.2,best_vina=-6.8)
    seed = discov.build_seed_text([rec,r2],'ctx')
    assert 'compound_b' in seed
run('build_seed_text handles multiple records', t_seed_multi_records)

def t_seed_strong_affinity_label():
    seed = discov.build_seed_text([make_record(best_score=-9.5)],'ctx')
    assert 'strong' in seed
run('build_seed_text labels strong affinity (< -8)', t_seed_strong_affinity_label)

def t_seed_weak_affinity_label():
    seed = discov.build_seed_text([make_record(best_score=-4.0)],'ctx')
    assert 'weak' in seed
run('build_seed_text labels weak affinity (> -6)', t_seed_weak_affinity_label)

def t_sim_requirement():
    req = discov.DrugDiscoverySimulation.get_simulation_requirement(
        'staurosporine','CDK2',-9.8,'ctx')
    assert 'staurosporine' in req and 'CDK2' in req and '-9.8' in req
run('get_simulation_requirement contains compound/target/score', t_sim_requirement)

def t_report_requirement_strong():
    rep = discov.DrugDiscoverySimulation.suggest_report_requirement('staurosporine','CDK2',-9.8)
    assert 'staurosporine' in rep
    assert 'strong' in rep or '-9.8' in rep
run('suggest_report_requirement (strong score)', t_report_requirement_strong)

def t_report_requirement_weak():
    rep = discov.DrugDiscoverySimulation.suggest_report_requirement('compound_x','CDK2',-4.0)
    assert 'weak' in rep or '-4.0' in rep
run('suggest_report_requirement (weak score)', t_report_requirement_weak)

def t_discovery_sim_instantiates():
    ds = discov.DrugDiscoverySimulation()
    assert ds is not None
run('DrugDiscoverySimulation instantiates', t_discovery_sim_instantiates)

# ──────────────────────────────────────────────────────────────────
# Summary
# ──────────────────────────────────────────────────────────────────
print()
print('='*50)
total = len(PASS)+len(FAIL)
print(f'  {len(PASS)}/{total} tests passed', end='')
if not FAIL:
    print('  ALL PASSED ✓')
else:
    print(f'  ({len(FAIL)} failed)')
    for name,e in FAIL:
        print(f'    ✗ {name}: {e}')
print('='*50)

# ──────────────────────────────────────────────────────────────────
# Phase 4: API route syntax + basic call paths
# ──────────────────────────────────────────────────────────────────
print('\n[Phase 4] api/docking.py — route logic')
print('-'*40)

# Re-stub Flask to capture route behaviour
import ast
docking_api_path = os.path.join(BASE, 'app/api/docking.py')
if not os.path.exists(docking_api_path):
    docking_api_path = os.path.join(os.path.dirname(__file__), 'docking.py')
src = ''
try:
    with open(docking_api_path) as f: src = f.read()
except FileNotFoundError:
    pass

def t_api_syntax():
    ast.parse(src)
run('docking.py parses without syntax errors', t_api_syntax)

def t_api_has_routes():
    # Check that all 5 expected routes are defined
    expected = ['/health','/campaign/start','/campaign/<campaign_id>',
                '/campaign/<campaign_id>/stop','/graph/write','/discovery/prepare']
    for route in expected:
        assert route in src, f"Missing route: {route}"
run('all 5 routes present in source', t_api_has_routes)

def t_api_imports_bridge():
    assert 'DockingCampaignRunner' in src
    assert 'DockingJob' in src
    assert 'ZepDockingWriter' in src
    assert 'DrugDiscoverySimulation' in src
run('api imports all bridge classes', t_api_imports_bridge)

def t_api_registers_blueprint():
    # docking_bp must be created
    assert 'docking_bp = Blueprint' in src
run('docking_bp Blueprint created', t_api_registers_blueprint)

# ──────────────────────────────────────────────────────────────────
# Phase 5: app/__init__.py has docking_bp registered
# ──────────────────────────────────────────────────────────────────
print('\n[Phase 5] Flask app wiring')
print('-'*40)

app_init_path = os.path.join(BASE, 'app/__init__.py')
api_init_path = os.path.join(BASE, 'app/api/__init__.py')
app_init = ''
api_init = ''
try:
    with open(app_init_path) as f: app_init = f.read()
except FileNotFoundError:
    pass
try:
    with open(api_init_path) as f: api_init = f.read()
except FileNotFoundError:
    pass

def t_app_imports_docking_bp():
    assert 'docking_bp' in app_init
run('app/__init__ imports docking_bp', t_app_imports_docking_bp)

def t_app_registers_docking():
    assert "register_blueprint(docking_bp" in app_init
    assert "url_prefix='/api/docking'" in app_init
run('app/__init__ registers blueprint at /api/docking', t_app_registers_docking)

def t_api_init_imports_docking():
    assert 'docking' in api_init
run('api/__init__ imports docking module', t_api_init_imports_docking)

def t_config_has_geock_key():
    cfg_path = os.path.join(BASE, 'app/config.py')
    if not os.path.exists(cfg_path):
        # Skip if config doesn't exist (standalone bridge test)
        return
    with open(cfg_path) as f:
        cfg = f.read()
    assert 'GEOCK_WEIGHTS_DIR' in cfg
run('Config has GEOCK_WEIGHTS_DIR', t_config_has_geock_key)

def t_env_example_has_geock():
    env_path = os.path.join(BASE, '..', '.env.example')
    if not os.path.exists(env_path):
        # Skip if .env.example doesn't exist (standalone bridge test)
        return
    with open(env_path) as f:
        env = f.read()
    assert 'GEOCK_WEIGHTS_DIR' in env
run('.env.example documents GEOCK_WEIGHTS_DIR', t_env_example_has_geock)

# ──────────────────────────────────────────────────────────────────
# Phase 6: end-to-end data flow (no network)
# ──────────────────────────────────────────────────────────────────
print('\n[Phase 6] End-to-end data flow')
print('-'*40)

def t_e2e_record_to_episodes_to_text():
    """Full pipeline: DockingRecord → episodes → combined text ready for Zep"""
    rec = make_record(best_score=-10.2, used_pocket_gnn=True)
    eps = writer.build_episodes(rec, baseline_score=-8.0)
    combined = '\n\n'.join(eps)
    # Must contain all key facts
    assert 'CDK2' in combined
    assert 'staurosporine' in combined
    assert '-10.200' in combined or '-10.2' in combined
    assert 'pocket graph' in combined.lower() or 'gnn' in combined.lower()
    assert 'better' in combined
    assert len(combined) > 200
run('record→episodes→combined text has all key facts', t_e2e_record_to_episodes_to_text)

def t_e2e_multi_record_campaign_flow():
    """Simulate: 3 jobs → CampaignState tracking → best score tracking"""
    import threading, tempfile, os
    records = [
        make_record(job_id='r1', best_score=-9.5),
        make_record(job_id='r2', best_score=-7.2),
        make_record(job_id='r3', best_score=-11.0),
    ]
    # Manually run what the campaign runner does for each completed job
    state = runner.CampaignState('flow_test','g1',n_jobs=3)
    for rec in records:
        job = runner.DockingJob(rec.job_id,'r.pdbqt','l.sdf')
        job.status = runner.JobStatus.COMPLETED
        job.best_score = rec.best_score
        state.n_completed += 1
        if state.best_score is None or job.best_score < state.best_score:
            state.best_score  = job.best_score
            state.best_job_id = job.job_id
        done = state.n_completed + state.n_failed
        state.progress_pct = round(done / state.n_jobs * 100, 1)
    assert state.n_completed == 3
    assert abs(state.best_score - (-11.0)) < 1e-6
    assert state.best_job_id == 'r3'
    assert state.progress_pct == 100.0
run('multi-job campaign flow: best score tracked correctly', t_e2e_multi_record_campaign_flow)

def t_e2e_seed_to_sim_requirement():
    """Seed text → simulation_requirement → report_requirement all consistent"""
    rec = make_record(receptor_name='BACE1', ligand_name='compound_42', best_score=-9.1)
    seed = discov.build_seed_text([rec], 'BACE1 is implicated in Alzheimers.',
                                  competing_compounds=['verubecestat'])
    sim_req = discov.DrugDiscoverySimulation.get_simulation_requirement(
        'compound_42','BACE1',-9.1,'ctx')
    rep_req = discov.DrugDiscoverySimulation.suggest_report_requirement(
        'compound_42','BACE1',-9.1)
    # All three mention same entities
    for text, label in [(seed,'seed'),(sim_req,'sim_req'),(rep_req,'rep_req')]:
        assert 'compound_42' in text, f'{label} missing compound_42'
        assert 'BACE1' in text, f'{label} missing BACE1'
run('seed/sim_req/rep_req all reference same compound+target', t_e2e_seed_to_sim_requirement)

def t_e2e_from_geock_result_stub():
    """Test ZepDockingWriter.from_geock_result with a mock DockingResult"""
    class MockPose:
        rank=1; vina_score=-9.1; ensemble_score=-9.8; hopfield_bonus=0.35
        pose_vector=[12.5,-3.2,8.1,0,0,0]+[0]*18
    class MockStage1:
        box_center=(12.5,-3.2,8.1); box_size=(20.,20.,20.); n_torsions=5
    class MockResult:
        best_score=-9.8; best_vina=-9.1; total_runtime_s=14.3
        top_poses=[MockPose()]
        stage1=MockStage1()
        used_attention_vae=True; used_contrastive=False
        used_pocket_gnn=False; used_auto_detection=False
    rec = writer.ZepDockingWriter.from_geock_result(
        job_id='1atp',receptor_path='data/1atp_rec.pdbqt',
        ligand_path='data/1atp_lig.sdf',dock_result=MockResult()
    )
    assert rec.job_id == '1atp'
    assert rec.receptor_name == '1atp_rec'
    assert rec.ligand_name == '1atp_lig'
    assert abs(rec.best_score - (-9.8)) < 1e-6
    assert rec.used_attention_vae == True
    assert len(rec.top_poses) == 1
run('from_geock_result() converts MockDockingResult correctly', t_e2e_from_geock_result_stub)

# ──────────────────────────────────────────────────────────────────
# Final summary
# ──────────────────────────────────────────────────────────────────
print()
print('='*55)
total = len(PASS)+len(FAIL)
print(f'  {len(PASS)}/{total} tests passed', end='')
if not FAIL:
    print('  ALL PASSED ✓')
else:
    print(f'  ({len(FAIL)} failed)')
    for name,e in FAIL:
        print(f'    ✗ {name}: {e}')
print('='*55)

# ──────────────────────────────────────────────────────────────────
# Phase 7: web_scout.py — data containers and cache (no network)
# ──────────────────────────────────────────────────────────────────
print('\n[Phase 7] web_scout.py — containers + cache')
print('-'*40)

scout_mod = _load('app/services/geock_bridge/web_scout.py',
                  'app.services.geock_bridge.web_scout')

def t_crystal_structure():
    cs = scout_mod.CrystalStructure(
        pdb_id='1ATP', resolution_ang=1.9, ligand_id='ATP',
        ligand_centroid=(12.5,-3.2,8.1), ligand_bbox=(8.0,6.0,7.0),
        ligand_heavy_atoms=31, ligand_smiles='C1=NC2=C(N1)',
    )
    assert cs.pdb_id == '1ATP'
    assert cs.resolution_ang == 1.9
run('CrystalStructure dataclass fields', t_crystal_structure)

def t_affinity_record_dg():
    ar = scout_mod.AffinityRecord(
        chembl_assay_id='CHEMBL123', activity_type='Ki',
        activity_value=10.0, activity_units='nM',
        pchembl_value=8.0,   # -log10(10nM) = 8.0
        assay_description='test', target_name='CDK2', compound_name='staurosporine'
    )
    dg = ar.estimated_dg_kcal
    assert dg is not None
    # ΔG = -1.364 * 8.0 = -10.912 kcal/mol
    assert abs(dg - (-10.912)) < 0.01, f"got {dg}"
run('AffinityRecord.estimated_dg_kcal correct', t_affinity_record_dg)

def t_affinity_record_no_pchembl():
    ar = scout_mod.AffinityRecord(
        chembl_assay_id='', activity_type='IC50',
        activity_value=100.0, activity_units='nM',
        pchembl_value=None,
        assay_description='', target_name='', compound_name=''
    )
    assert ar.estimated_dg_kcal is None
run('AffinityRecord.estimated_dg_kcal=None when pchembl absent', t_affinity_record_no_pchembl)

def t_scout_result_empty():
    sr = scout_mod.ScoutResult('CDK2','staurosporine')
    assert not sr.found_anything
    assert sr.best_crystal is None
    assert sr.best_affinity is None
    assert sr.pocket_center is None
    assert sr.box_size is None
    assert sr.expected_score_range is None
run('empty ScoutResult properties', t_scout_result_empty)

def t_scout_result_with_crystal():
    cs = scout_mod.CrystalStructure(
        pdb_id='1ATP', resolution_ang=1.9, ligand_id='ATP',
        ligand_centroid=(12.5,-3.2,8.1), ligand_bbox=(8.0,6.0,7.0),
        ligand_heavy_atoms=31,
    )
    sr = scout_mod.ScoutResult('CDK2','ATP',crystal_structures=[cs])
    assert sr.found_anything
    assert sr.best_crystal.pdb_id == '1ATP'
    assert sr.pocket_center == (12.5,-3.2,8.1)
    bs = sr.box_size
    # Each dim should be ligand_bbox + 8Å, min 15Å
    assert bs is not None and abs(bs[0] - 16.0) < 0.1  # 8+8=16
run('ScoutResult.pocket_center/box_size from crystal', t_scout_result_with_crystal)

def t_scout_result_best_crystal_resolution():
    cs1 = scout_mod.CrystalStructure('1ATP',1.9,'ATP',(0,0,0),(8,6,7),31)
    cs2 = scout_mod.CrystalStructure('2XYZ',2.5,'ATP',(1,1,1),(9,7,8),31)
    sr  = scout_mod.ScoutResult('CDK2','ATP',crystal_structures=[cs2,cs1])
    # best_crystal = lowest resolution (1.9Å = 1ATP)
    assert sr.best_crystal.pdb_id == '1ATP'
run('best_crystal picks lowest resolution', t_scout_result_best_crystal_resolution)

def t_scout_result_best_affinity():
    ar1 = scout_mod.AffinityRecord('a1','Ki',10.,'nM',8.0,'','CDK2','cpd')
    ar2 = scout_mod.AffinityRecord('a2','IC50',100.,'nM',7.0,'','CDK2','cpd')
    sr  = scout_mod.ScoutResult('CDK2','cpd',affinity_records=[ar1,ar2])
    assert sr.best_affinity.pchembl_value == 8.0  # highest pchembl
run('best_affinity picks highest pChEMBL', t_scout_result_best_affinity)

def t_scout_result_score_range():
    ar1 = scout_mod.AffinityRecord('a1','Ki',10.,'nM',8.0,'','CDK2','c')
    ar2 = scout_mod.AffinityRecord('a2','Ki',100.,'nM',7.0,'','CDK2','c')
    sr  = scout_mod.ScoutResult('CDK2','c',affinity_records=[ar1,ar2])
    lo, hi = sr.expected_score_range
    # ΔG for pChEMBL=8: -10.912; pChEMBL=7: -9.548
    # range = (min-2, max+2) = (-12.912, -7.548)
    assert lo < -12.0 and hi > -9.0
run('expected_score_range computed correctly', t_scout_result_score_range)

def t_scout_result_n_torsions():
    cs = scout_mod.CrystalStructure('1ATP',1.9,'ATP',(0,0,0),(8,6,7),31)
    sr = scout_mod.ScoutResult('CDK2','ATP',crystal_structures=[cs])
    # 31 heavy atoms // 3 = 10 torsions
    assert sr.n_torsions_hint == 10
run('n_torsions_hint = heavy_atoms // 3', t_scout_result_n_torsions)

def t_scout_result_roundtrip():
    cs = scout_mod.CrystalStructure('1ATP',1.9,'ATP',(12.5,-3.2,8.1),(8.,6.,7.),31)
    ar = scout_mod.AffinityRecord('a1','Ki',10.,'nM',8.0,'test','CDK2','cpd')
    sr = scout_mod.ScoutResult('CDK2','cpd',
                               crystal_structures=[cs],affinity_records=[ar])
    d  = sr.to_dict()
    sr2 = scout_mod.ScoutResult.from_dict(d)
    assert sr2.receptor_query == 'CDK2'
    assert len(sr2.crystal_structures) == 1
    assert sr2.crystal_structures[0].pdb_id == '1ATP'
    assert len(sr2.affinity_records) == 1
    assert sr2.affinity_records[0].pchembl_value == 8.0
run('ScoutResult to_dict/from_dict roundtrip', t_scout_result_roundtrip)

def t_count_heavy_atoms():
    # C10H14N5O13P3 = 10+5+13+3 = 31 (ATP)
    assert scout_mod._count_heavy_atoms('C10 H14 N5 O13 P3') == 31
    # C29H33N7O (imatinib approximate)
    assert scout_mod._count_heavy_atoms('C29 H33 N7 O') == 37
run('_count_heavy_atoms parses formula correctly', t_count_heavy_atoms)

def t_cache_miss_hit():
    import tempfile, os
    with tempfile.TemporaryDirectory() as td:
        cache = scout_mod.ScoutCache(td)
        # Miss
        assert cache.get('CDK2','ATP') is None
        # Write
        sr = scout_mod.ScoutResult('CDK2','ATP',sources_queried=['PDB'])
        cache.set(sr)
        # Hit
        loaded = cache.get('CDK2','ATP')
        assert loaded is not None
        assert loaded.receptor_query == 'CDK2'
run('ScoutCache miss/write/hit', t_cache_miss_hit)

def t_cache_invalidate():
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        cache = scout_mod.ScoutCache(td)
        sr = scout_mod.ScoutResult('P','L')
        cache.set(sr)
        assert cache.get('P','L') is not None
        ok = cache.invalidate('P','L')
        assert ok
        assert cache.get('P','L') is None
run('ScoutCache.invalidate() clears entry', t_cache_invalidate)

def t_cache_different_keys():
    import tempfile
    with tempfile.TemporaryDirectory() as td:
        cache = scout_mod.ScoutCache(td)
        sr1 = scout_mod.ScoutResult('CDK2','ATP')
        sr2 = scout_mod.ScoutResult('BACE1','verubecestat')
        cache.set(sr1); cache.set(sr2)
        loaded1 = cache.get('CDK2','ATP')
        loaded2 = cache.get('BACE1','verubecestat')
        assert loaded1.receptor_query == 'CDK2'
        assert loaded2.receptor_query == 'BACE1'
run('cache stores different receptor-ligand pairs separately', t_cache_different_keys)

# ──────────────────────────────────────────────────────────────────
# Phase 8: guided_dock.py — constraint builder
# ──────────────────────────────────────────────────────────────────
print('\n[Phase 8] guided_dock.py — constraint builder')
print('-'*40)

guided_mod = _load('app/services/geock_bridge/guided_dock.py',
                   'app.services.geock_bridge.guided_dock')
GuidanceMode = guided_mod.GuidanceMode

def make_full_scout():
    cs = scout_mod.CrystalStructure('1ATP',1.9,'ATP',(12.5,-3.2,8.1),(8.,6.,7.),31,'SMILES')
    ar = scout_mod.AffinityRecord('a1','Ki',10.,'nM',8.0,'test','CDK2','ATP')
    return scout_mod.ScoutResult('CDK2','ATP',crystal_structures=[cs],affinity_records=[ar])

def make_crystal_only():
    cs = scout_mod.CrystalStructure('1ATP',1.9,'ATP',(12.5,-3.2,8.1),(8.,6.,7.),31)
    return scout_mod.ScoutResult('CDK2','ATP',crystal_structures=[cs])

def make_affinity_only():
    ar = scout_mod.AffinityRecord('a1','Ki',10.,'nM',8.0,'test','CDK2','ATP')
    return scout_mod.ScoutResult('CDK2','ATP',affinity_records=[ar])

def t_mode_fully_guided():
    pkg = guided_mod.build_guidance(make_full_scout())
    assert pkg.mode == GuidanceMode.FULLY_GUIDED
run('build_guidance → FULLY_GUIDED when crystal+affinity', t_mode_fully_guided)

def t_mode_pocket_guided():
    pkg = guided_mod.build_guidance(make_crystal_only())
    assert pkg.mode == GuidanceMode.POCKET_GUIDED
run('build_guidance → POCKET_GUIDED when crystal only', t_mode_pocket_guided)

def t_mode_score_guided():
    pkg = guided_mod.build_guidance(make_affinity_only())
    assert pkg.mode == GuidanceMode.SCORE_GUIDED
run('build_guidance → SCORE_GUIDED when affinity only', t_mode_score_guided)

def t_mode_unguided():
    sr  = scout_mod.ScoutResult('X','Y')
    pkg = guided_mod.build_guidance(sr)
    assert pkg.mode == GuidanceMode.UNGUIDED
run('build_guidance → UNGUIDED when nothing found', t_mode_unguided)

def t_pocket_center_set():
    pkg = guided_mod.build_guidance(make_full_scout())
    assert pkg.pocket_center == (12.5,-3.2,8.1)
run('pocket_center extracted from crystal centroid', t_pocket_center_set)

def t_box_size_margin():
    pkg = guided_mod.build_guidance(make_full_scout())
    # bbox=(8,6,7), +8Å each side, min 15Å
    bs = pkg.box_size
    assert bs is not None
    assert abs(bs[0] - 16.0) < 0.1   # 8+8=16
    assert abs(bs[1] - 15.0) < 0.1   # 6+8=14 → min 15
    assert abs(bs[2] - 15.0) < 0.1   # 7+8=15
run('box_size = bbox+8Å per side, min 15Å', t_box_size_margin)

def t_n_torsions_from_crystal():
    pkg = guided_mod.build_guidance(make_full_scout())
    assert pkg.n_torsions == 10   # 31//3=10
run('n_torsions = heavy_atoms//3', t_n_torsions_from_crystal)

def t_score_range_from_affinity():
    pkg = guided_mod.build_guidance(make_full_scout())
    assert pkg.expected_score_min is not None
    assert pkg.expected_score_max is not None
    assert pkg.expected_score_min < pkg.expected_score_max
run('score range extracted from affinity', t_score_range_from_affinity)

def t_crystal_pose_vector_shape():
    import numpy as np
    pkg = guided_mod.build_guidance(make_full_scout())
    assert pkg.crystal_pose_vector is not None
    assert pkg.crystal_pose_vector.shape == (24,)
    assert abs(pkg.crystal_pose_vector[0] - 12.5) < 0.01
    assert abs(pkg.crystal_pose_vector[1] - (-3.2)) < 0.01
    assert abs(pkg.crystal_pose_vector[2] - 8.1) < 0.01
    assert all(pkg.crystal_pose_vector[3:] == 0)   # rotations+torsions=0
run('crystal_pose_vector [24] with centroid at [0:3]', t_crystal_pose_vector_shape)

def t_unguided_no_pose_vector():
    pkg = guided_mod.build_guidance(scout_mod.ScoutResult('X','Y'))
    assert pkg.crystal_pose_vector is None
run('unguided → crystal_pose_vector is None', t_unguided_no_pose_vector)

def t_apply_to_config():
    pkg = guided_mod.build_guidance(make_full_scout())
    class _S1:
        n_poses=1000; box_size=(20.,20.,20.)
    class _S3:
        n_vae_samples=30
    class _S4:
        mc_steps=300
    class _SOM:
        finetune_epochs=10
    class FakeCfg:
        box_center=None
        stage1=_S1(); stage3=_S3(); stage4=_S4(); som=_SOM()
    cfg = FakeCfg()
    guided_mod.apply_to_config(pkg, cfg)
    assert cfg.box_center == (12.5,-3.2,8.1)
    bs = cfg.stage1.box_size
    assert abs(bs[0]-16.0)<0.1
    assert cfg.som.finetune_epochs <= 5     # halved from 10
    assert cfg.stage3.n_vae_samples > 30   # increased for score guidance
run('apply_to_config sets box_center, reduces finetune_epochs, increases n_vae_samples', t_apply_to_config)

def t_validate_consistent():
    class FakeResult:
        best_score = -10.5
    pkg = guided_mod.build_guidance(make_affinity_only())
    # expected_score_range for pchembl=8 ≈ (-12.9, -7.5)
    v = guided_mod.validate_engine_result(FakeResult(), pkg)
    assert v['consistent'] == True
run('validation: score within range → consistent', t_validate_consistent)

def t_validate_too_strong():
    class FakeResult:
        best_score = -15.0   # way stronger than experimental
    pkg = guided_mod.build_guidance(make_affinity_only())
    # Use tolerance=0 so -15 is clearly outside range (~-12.9 to -8.9)
    v = guided_mod.validate_engine_result(FakeResult(), pkg, tolerance=0.0)
    assert v['consistent'] == False, f"expected False, got message: {v['message']}"
    assert 'stronger' in v['message']
run('validation: score too strong → inconsistent', t_validate_too_strong)

def t_validate_no_data():
    class FakeResult:
        best_score = -9.0
    pkg = guided_mod.build_guidance(scout_mod.ScoutResult('X','Y'))
    v = guided_mod.validate_engine_result(FakeResult(), pkg)
    assert v['consistent'] == True
    assert 'No experimental' in v['message']
run('validation: no experimental data → always consistent', t_validate_no_data)

def t_guidance_summary_str():
    pkg = guided_mod.build_guidance(make_full_scout())
    s = pkg.summary()
    assert '1ATP' in s and 'fully_guided' in s.lower()
run('GuidancePackage.summary() contains pdb_id and mode', t_guidance_summary_str)

# ──────────────────────────────────────────────────────────────────
# Final summary
# ──────────────────────────────────────────────────────────────────
print()
print('='*55)
total = len(PASS)+len(FAIL)
print(f'  {len(PASS)}/{total} tests passed', end='')
if not FAIL:
    print('  ALL PASSED ✓')
else:
    print(f'  ({len(FAIL)} failed)')
    for name,e in FAIL:
        print(f'    ✗ {name}: {e}')
print('='*55)
