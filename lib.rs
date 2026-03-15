use pyo3::prelude::*;
use pyo3::exceptions::PyValueError;
use rand::prelude::*;

use rand_distr::{Normal, Uniform};

const POSE_DIM:    usize = 24;
const N_RIGID:     usize = 6;
const MAX_TORSIONS: usize = 18;

#[derive(Clone, Debug)]
struct Pose {
    dof: [f64; POSE_DIM],
    score: f64,
    n_torsions: usize,
}

impl Pose {
    fn new(dof: [f64; POSE_DIM], score: f64, n_torsions: usize) -> Self {
        Pose { dof, score, n_torsions }
    }
}

fn perturb_translation(dof: &mut [f64; POSE_DIM], rng: &mut impl Rng, step: f64) {
    let n = Normal::new(0.0, step).unwrap();
    for i in 0..3 { dof[i] += n.sample(rng); }
}

fn perturb_rotation(dof: &mut [f64; POSE_DIM], rng: &mut impl Rng, step: f64) {
    let n = Normal::new(0.0, step * 0.3).unwrap();
    for i in 3..6 {
        dof[i] += n.sample(rng);
        dof[i] = dof[i].rem_euclid(2.0 * std::f64::consts::PI);
        if dof[i] > std::f64::consts::PI { dof[i] -= 2.0 * std::f64::consts::PI; }
    }
}

fn perturb_torsions(dof: &mut [f64; POSE_DIM], rng: &mut impl Rng, step: f64, n_tors: usize) {
    let n = Normal::new(0.0, step * 0.5).unwrap();
    for i in N_RIGID..N_RIGID + n_tors {
        dof[i] += n.sample(rng);
        dof[i] = dof[i].rem_euclid(2.0 * std::f64::consts::PI);
        if dof[i] > std::f64::consts::PI { dof[i] -= 2.0 * std::f64::consts::PI; }
    }
}

fn random_move(dof: &mut [f64; POSE_DIM], rng: &mut impl Rng, step: f64, n_tors: usize) {
    match rng.gen_range(0..3u8) {
        0 => perturb_translation(dof, rng, step),
        1 => perturb_rotation(dof, rng, step),
        _ => { if n_tors > 0 { perturb_torsions(dof, rng, step, n_tors); } else { perturb_translation(dof, rng, step); } }
    }
}

fn score_stub(dof: &[f64; POSE_DIM], bc: &[f64; 3], bs: &[f64; 3], n_tors: usize) -> f64 {
    let dx = dof[0] - bc[0]; let dy = dof[1] - bc[1]; let dz = dof[2] - bc[2];
    if dx.abs() > bs[0]/2.0 || dy.abs() > bs[1]/2.0 || dz.abs() > bs[2]/2.0 { return 1000.0; }
    let dist_sq = dx*dx + dy*dy + dz*dz;
    -10.0 * (-dist_sq / 50.0).exp() + 0.1 * n_tors as f64
}

fn metropolis(delta: f64, temp: f64, rng: &mut impl Rng) -> bool {
    if delta <= 0.0 { return true; }
    rng.gen::<f64>() < (-delta / temp).exp()
}

fn mc_sample_inner(n_poses: usize, bc: [f64;3], bs: [f64;3], n_tors: usize,
    temp: f64, step: f64, seed: u64, steps_per_pose: usize) -> Vec<Pose> {
    let mut rng = StdRng::seed_from_u64(seed);
    let n_tors = n_tors.min(MAX_TORSIONS);
    let mut dof = [0.0f64; POSE_DIM];
    let ux = Uniform::new(-bs[0]/2.0, bs[0]/2.0);
    let uy = Uniform::new(-bs[1]/2.0, bs[1]/2.0);
    let uz = Uniform::new(-bs[2]/2.0, bs[2]/2.0);
    let ut = Uniform::new(-std::f64::consts::PI, std::f64::consts::PI);
    dof[0] = bc[0] + ux.sample(&mut rng);
    dof[1] = bc[1] + uy.sample(&mut rng);
    dof[2] = bc[2] + uz.sample(&mut rng);
    for i in 3..6 { dof[i] = ut.sample(&mut rng); }
    for i in N_RIGID..N_RIGID+n_tors { dof[i] = ut.sample(&mut rng); }
    let mut cur_score = score_stub(&dof, &bc, &bs, n_tors);
    let mut collected = Vec::with_capacity(n_poses);
    let mut step = step;
    let mut n_acc = 0usize; let mut n_try = 0usize;
    while collected.len() < n_poses {
        for _ in 0..steps_per_pose {
            let mut trial = dof;
            random_move(&mut trial, &mut rng, step, n_tors);
            let ts = score_stub(&trial, &bc, &bs, n_tors);
            n_try += 1;
            if metropolis(ts - cur_score, temp, &mut rng) { dof = trial; cur_score = ts; n_acc += 1; }
            if n_try % 100 == 0 {
                let rate = n_acc as f64 / n_try as f64;
                if rate < 0.20 { step *= 0.9; } else if rate > 0.40 { step *= 1.1; }
                step = step.clamp(0.1, 5.0);
            }
        }
        collected.push(Pose::new(dof, cur_score, n_tors));
    }
    collected
}

fn mc_refine_inner(poses: Vec<[f64;POSE_DIM]>, scores: Vec<f64>,
    som_w: Vec<[f64;POSE_DIM]>, neighbors: Vec<Vec<usize>>,
    n_tors: usize, mc_steps: usize, temp: f64,
    bc: [f64;3], bs: [f64;3], seed: u64) -> (Vec<[f64;POSE_DIM]>, Vec<f64>) {
    let mut rng = StdRng::seed_from_u64(seed);
    let n_tors = n_tors.min(MAX_TORSIONS);
    let mut out_poses = Vec::with_capacity(poses.len());
    let mut out_scores = Vec::with_capacity(scores.len());
    for (pi, init) in poses.iter().enumerate() {
        let mut cur = *init;
        let mut cur_s = scores[pi];
        let nbrs = &neighbors[pi];
        for si in 0..mc_steps {
            let mut trial = cur;
            if si % 5 == 0 && !nbrs.is_empty() && !som_w.is_empty() {
                let nn = nbrs[rng.gen_range(0..nbrs.len())];
                if nn < som_w.len() {
                    let w = som_w[nn];
                    let noise = Normal::new(0.0, 0.3).unwrap();
                    for d in 0..POSE_DIM { trial[d] = cur[d] + 0.2*(w[d]-cur[d]) + noise.sample(&mut rng); }
                }
            } else { random_move(&mut trial, &mut rng, 0.5, n_tors); }
            let ts = score_stub(&trial, &bc, &bs, n_tors);
            if metropolis(ts - cur_s, temp, &mut rng) { cur = trial; cur_s = ts; }
        }
        out_poses.push(cur);
        out_scores.push(cur_s);
    }
    (out_poses, out_scores)
}

#[pyfunction]
#[pyo3(signature = (n_poses, box_center, box_size, n_torsions, temperature=1.2, step_size=2.0, seed=42, mc_steps_per_pose=50))]
fn mc_sample(n_poses: usize, box_center: Vec<f64>, box_size: Vec<f64>, n_torsions: usize,
    temperature: f64, step_size: f64, seed: u64, mc_steps_per_pose: usize)
    -> PyResult<(Vec<Vec<f64>>, Vec<f64>)> {
    if box_center.len() != 3 { return Err(PyValueError::new_err("box_center must have 3 elements")); }
    if box_size.len() != 3   { return Err(PyValueError::new_err("box_size must have 3 elements")); }
    if n_poses == 0           { return Err(PyValueError::new_err("n_poses must be > 0")); }
    if temperature <= 0.0     { return Err(PyValueError::new_err("temperature must be > 0")); }
    let bc = [box_center[0], box_center[1], box_center[2]];
    let bs = [box_size[0],   box_size[1],   box_size[2]];
    let poses = mc_sample_inner(n_poses, bc, bs, n_torsions, temperature, step_size, seed, mc_steps_per_pose);
    Ok((poses.iter().map(|p| p.dof.to_vec()).collect(), poses.iter().map(|p| p.score).collect()))
}

#[pyfunction]
#[pyo3(signature = (poses, scores, som_weights, neighbor_indices, n_torsions, mc_steps=500, temperature=0.8, box_center=vec![0.0,0.0,0.0], box_size=vec![20.0,20.0,20.0], seed=42))]
fn mc_refine(poses: Vec<Vec<f64>>, scores: Vec<f64>, som_weights: Vec<Vec<f64>>,
    neighbor_indices: Vec<Vec<usize>>, n_torsions: usize, mc_steps: usize,
    temperature: f64, box_center: Vec<f64>, box_size: Vec<f64>, seed: u64)
    -> PyResult<(Vec<Vec<f64>>, Vec<f64>)> {
    if poses.len() != scores.len() { return Err(PyValueError::new_err("poses/scores length mismatch")); }
    let mut pa = Vec::new();
    for p in &poses {
        if p.len() != POSE_DIM { return Err(PyValueError::new_err(format!("pose must be dim {}", POSE_DIM))); }
        let mut a = [0.0f64; POSE_DIM]; a.copy_from_slice(p); pa.push(a);
    }
    let mut sa = Vec::new();
    for w in &som_weights {
        if w.len() != POSE_DIM { return Err(PyValueError::new_err("som_weight dim wrong")); }
        let mut a = [0.0f64; POSE_DIM]; a.copy_from_slice(w); sa.push(a);
    }
    let bc = [box_center[0], box_center[1], box_center[2]];
    let bs = [box_size[0],   box_size[1],   box_size[2]];
    let (rp, rs) = mc_refine_inner(pa, scores, sa, neighbor_indices, n_torsions, mc_steps, temperature, bc, bs, seed);
    Ok((rp.iter().map(|a| a.to_vec()).collect(), rs))
}

#[pyfunction]
fn pose_rmsd_matrix(poses: Vec<Vec<f64>>) -> PyResult<Vec<Vec<f64>>> {
    let n = poses.len();
    let mut m = vec![vec![0.0f64; n]; n];
    for i in 0..n { for j in i+1..n {
        let r: f64 = poses[i].iter().zip(poses[j].iter()).map(|(a,b)|(a-b).powi(2)).sum::<f64>().sqrt();
        m[i][j] = r; m[j][i] = r;
    }}
    Ok(m)
}

#[pyfunction]
fn run_tests() -> PyResult<String> {
    let mut results = Vec::new();
    let (poses, scores) = mc_sample(100, vec![0.0,0.0,0.0], vec![20.0,20.0,20.0], 5, 1.2, 2.0, 42, 50)?;
    assert!(poses.len()==100 && scores.len()==100 && poses[0].len()==POSE_DIM);
    results.push("PASS: mc_sample returns 100 poses dim 24".to_string());
    for p in &poses { assert!(p[0].abs()<=10.0 && p[1].abs()<=10.0 && p[2].abs()<=10.0); }
    results.push("PASS: all poses inside box".to_string());
    let (p2,_) = mc_sample(100,vec![0.0,0.0,0.0],vec![20.0,20.0,20.0],5,1.2,2.0,42,50)?;
    for (a,b) in poses.iter().zip(p2.iter()) { for (x,y) in a.iter().zip(b.iter()) { assert!((x-y).abs()<1e-10); } }
    results.push("PASS: same seed reproducible".to_string());
    let rmsd = pose_rmsd_matrix(poses[..5].to_vec())?;
    for i in 0..5 { for j in 0..5 { assert!((rmsd[i][j]-rmsd[j][i]).abs()<1e-10); } }
    results.push("PASS: RMSD matrix symmetric".to_string());
    let (rp,rs) = mc_refine(poses[..5].to_vec(),scores[..5].to_vec(),vec![vec![0.0;POSE_DIM];64],vec![vec![0,1,2];5],5,100,0.8,vec![0.0,0.0,0.0],vec![20.0,20.0,20.0],42)?;
    assert!(rp.len()==5 && rs.len()==5);
    results.push("PASS: mc_refine returns correct count".to_string());
    Ok(results.join("\n"))
}

#[pymodule]
fn geock_mc(_py: Python, m: &PyModule) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(mc_sample, m)?)?;
    m.add_function(wrap_pyfunction!(mc_refine, m)?)?;
    m.add_function(wrap_pyfunction!(pose_rmsd_matrix, m)?)?;
    m.add_function(wrap_pyfunction!(run_tests, m)?)?;
    m.add("POSE_DIM", POSE_DIM)?;
    m.add("MAX_TORSIONS", MAX_TORSIONS)?;
    Ok(())
}
