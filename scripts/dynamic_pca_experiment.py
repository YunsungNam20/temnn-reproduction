import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.utils import scatter
import numpy as np
import os
import json
from collections import defaultdict
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

# ── 하이퍼파라미터 ──────────────────────────────────────────
torch.manual_seed(42)
device    = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f"device: {device}")

d         = 32
L         = 3
lr        = 1e-4
epochs    = 20
NOISE_STD = 0.0001
SCALE     = 1000.0
ALPHA     = 3.0
DATA_DIR  = './data/deforming_plate'   # 데이터 경로에 맞게 변경
SAVE_DIR  = './checkpoints'
os.makedirs(SAVE_DIR, exist_ok=True)


# ── 데이터 로딩 ──────────────────────────────────────────────
def load_dataset(data_dir, split='train', max_samples=None):
    np_dir = os.path.join(data_dir, f'{split}_np')
    if os.path.exists(np_dir):
        files = sorted([f for f in os.listdir(np_dir) if f.endswith('.npz')])
        if max_samples:
            files = files[:max_samples]
        samples = []
        for fname in files:
            data = np.load(os.path.join(np_dir, fname), allow_pickle=True)
            samples.append({
                k: torch.tensor(
                    data[k].astype(np.float32)
                    if data[k].dtype != np.int32
                    else data[k].astype(np.int64)
                )
                for k in data.files
            })
        print(f"[{split}] {len(samples)}개 샘플 로드")
        return samples

    import tensorflow as tf
    meta_path = os.path.join(data_dir, 'meta.json')
    with open(meta_path) as f:
        meta = json.load(f)
    tfrecord_path = os.path.join(data_dir, f'{split}.tfrecord')
    raw_dataset   = tf.data.TFRecordDataset(tfrecord_path)
    samples = []
    os.makedirs(np_dir, exist_ok=True)
    for i, raw in enumerate(raw_dataset):
        if max_samples and i >= max_samples:
            break
        ex = tf.train.Example()
        ex.ParseFromString(raw.numpy())
        sample = {}
        for key, fm in meta['features'].items():
            raw_bytes = ex.features.feature[key].bytes_list.value[0]
            arr = np.frombuffer(raw_bytes, dtype=fm['dtype'])
            shape = [
                s if s is not None
                else arr.size // int(np.prod([x for x in fm['shape'] if x is not None]))
                for s in fm['shape']
            ]
            sample[key] = torch.tensor(arr.reshape(shape).copy())
        samples.append(sample)
        np.savez(os.path.join(np_dir, f'{i:05d}.npz'),
                 **{k: v.numpy() for k, v in sample.items()})
    print(f"[{split}] {len(samples)}개 샘플 변환 완료")
    return samples


# ── PCA 기반 Data-Driven Coordinate ──────────────────────────
def compute_data_driven_coords(pos):
    x_cm    = pos.mean(dim=0)
    x_tilde = pos - x_cm
    X       = x_tilde.T
    cov     = X @ X.T / (pos.shape[0] - 1)
    eigenvalues, eigenvectors = torch.linalg.eigh(cov)
    idx          = eigenvalues.argsort(descending=True)
    eigenvectors = eigenvectors[:, idx]
    b1, b2, b3  = eigenvectors[:, 0], eigenvectors[:, 1], eigenvectors[:, 2]
    x_min  = pos.min(dim=0).values
    x_max  = pos.max(dim=0).values
    x_bbox = (x_min + x_max) / 2
    v      = x_cm - x_bbox
    aligned = []
    for b in [b1, b2, b3]:
        if (b * v).sum() < 0:
            b = -b
        aligned.append(b)
    R     = torch.stack(aligned, dim=1)
    x_inv = (R.T @ x_tilde.T).T
    return x_inv, R, x_cm


def inverse_transform(pred_inv, R, x_cm):
    return (R @ pred_inv.T).T + x_cm


# ── Surface Mesh 및 Thickness ─────────────────────────────────
def extract_surface_mesh(cells):
    if isinstance(cells, list):
        cells = torch.tensor(cells)
    while cells.dim() > 2:
        cells = cells.squeeze(0)
    cells  = cells.long()
    combos = [(0,1,2), (0,1,3), (0,2,3), (1,2,3)]
    face_count = defaultdict(int)
    for c in cells.tolist():
        for i, j, k in combos:
            face = tuple(sorted([int(c[i]), int(c[j]), int(c[k])]))
            face_count[face] += 1
    surface_faces = [list(f) for f, cnt in face_count.items() if cnt == 1]
    if len(surface_faces) == 0:
        surface_faces = [[c[0], c[1], c[2]] for c in cells[:50].tolist()]
    return torch.tensor(surface_faces, dtype=torch.long)


def compute_vertex_normals(pos, faces):
    N  = pos.shape[0]
    v0 = pos[faces[:, 0]]
    v1 = pos[faces[:, 1]]
    v2 = pos[faces[:, 2]]
    face_normals   = torch.cross(v1 - v0, v2 - v0, dim=1)
    vertex_normals = torch.zeros(N, 3)
    for vi in range(3):
        vertex_normals.scatter_add_(
            0, faces[:, vi].unsqueeze(1).expand(-1, 3), face_normals)
    norms = vertex_normals.norm(dim=1, keepdim=True).clamp(min=1e-8)
    return vertex_normals / norms


def compute_thickness_pairs(pos, normals, d_ray=10.0):
    N           = pos.shape[0]
    target      = pos - d_ray * normals
    dist        = torch.cdist(target, pos)
    diff        = pos.unsqueeze(0) - pos.unsqueeze(1)
    dot         = (diff * normals.unsqueeze(1)).sum(dim=2)
    same_side   = dot >= 0
    idx         = torch.arange(N)
    same_side[idx, idx] = True
    dist_masked = dist.clone()
    dist_masked[same_side] = float('inf')
    pair_idx    = dist_masked.argmin(dim=1)
    thickness   = (pos - pos[pair_idx]).norm(dim=1)
    dot_product = (normals * normals[pair_idx]).sum(dim=1)
    return pair_idx, thickness, dot_product


def build_surface_edges(faces):
    edges = set()
    for f in faces.tolist():
        a, b, c = f
        for u, v in [(a,b),(b,c),(a,c)]:
            edges.add((u,v))
            edges.add((v,u))
    return torch.tensor(list(edges), dtype=torch.long).T


# ── 모델 ──────────────────────────────────────────────────────
def make_mlp(in_dim, out_dim, hidden=32):
    return nn.Sequential(
        nn.Linear(in_dim, hidden),
        nn.ReLU(),
        nn.Linear(hidden, out_dim),
    )


class TEMNN(nn.Module):
    def __init__(self, nf=10, ef=4, thick_ef=2, d=32, L=3,
                 alpha=3.0, use_coord=False):
        super().__init__()
        self.L         = L
        self.alpha     = alpha
        self.use_coord = use_coord
        self.tau       = nn.Parameter(torch.tensor(1.0))

        self.phi_node  = make_mlp(nf, d, d)
        self.phi_edge  = make_mlp(ef, d, d)
        self.phi_thick = make_mlp(thick_ef, d, d)

        if use_coord:
            self.phi_coord   = make_mlp(3, d, d)
            self.phi_combine = make_mlp(2*d, d, d)
        else:
            self.phi_combine = make_mlp(d, d, d)

        self.surf_edge_mlps  = nn.ModuleList([make_mlp(3*d, d, d) for _ in range(L)])
        self.surf_node_mlps  = nn.ModuleList([make_mlp(2*d, d, d) for _ in range(L)])
        self.thick_edge_mlps = nn.ModuleList([make_mlp(3*d, d, d) for _ in range(L)])
        self.thick_node_mlps = nn.ModuleList([make_mlp(2*d, d, d) for _ in range(L)])
        self.decoder         = make_mlp(d, 3, d)

    def thickness_activation(self, thickness):
        return 1.0 / (1.0 + torch.exp(self.alpha * (thickness - self.tau)))

    def forward(self, node_feat, edge_feat, edge_index,
                thick_feat, pair_idx, thickness,
                x_inv=None, R=None, x_cm=None):
        z        = self.phi_node(node_feat)
        e        = self.phi_edge(edge_feat)
        e_thick  = self.phi_thick(thick_feat)
        row, col = edge_index[0], edge_index[1]
        I        = self.thickness_activation(thickness)

        for l in range(self.L):
            e_new  = self.surf_edge_mlps[l](
                torch.cat([e, z[row], z[col]], dim=1)) + e
            agg    = scatter(e_new, col, dim=0, dim_size=z.size(0), reduce='sum')
            z_surf = self.surf_node_mlps[l](
                torch.cat([z, agg], dim=1)) + z
            e      = e_new
            e_thick_new = I.unsqueeze(1) * (
                self.thick_edge_mlps[l](
                    torch.cat([e_thick, z_surf, z_surf[pair_idx]], dim=1)
                ) + e_thick
            )
            z       = self.thick_node_mlps[l](
                torch.cat([z_surf, e_thick_new], dim=1)) + z_surf
            e_thick = e_thick_new

        if self.use_coord and x_inv is not None:
            z_coord = self.phi_coord(x_inv)
            z_final = self.phi_combine(torch.cat([z, z_coord], dim=1))
        else:
            z_final = self.phi_combine(z)

        pred_inv = self.decoder(z_final)

        if self.use_coord and R is not None and x_cm is not None:
            pred = inverse_transform(pred_inv, R, x_cm)
        else:
            pred = pred_inv

        return pred


# ── Dataset (x_inv 미리 계산해서 저장) ───────────────────────
class DeformingPlateDataset(torch.utils.data.Dataset):
    def __init__(self, samples, use_coord=False,
                 noise_std=0.0001, training=True, scale=1000.0):
        self.data      = []
        self.pairs     = []
        self.noise_std = noise_std
        self.training  = training
        self.scale     = scale
        self.use_coord = use_coord

        for si, s in enumerate(samples):
            T      = s['world_pos'].shape[0]
            pos_t0 = s['world_pos'][0]

            cells = s['cells']
            while cells.dim() > 2:
                cells = cells.squeeze(0)
            cells = cells.long()

            node_type = s['node_type']
            while node_type.dim() > 2:
                node_type = node_type.squeeze(0)
            node_type = node_type.long().squeeze(-1)

            surf_faces = extract_surface_mesh(cells)
            normals    = compute_vertex_normals(pos_t0, surf_faces)
            edge_index = build_surface_edges(surf_faces)
            pair_idx, thickness, dot_product = compute_thickness_pairs(pos_t0, normals)
            thick_feat = torch.stack([thickness, dot_product], dim=1)

            # x_inv를 모든 타임스텝에 대해 미리 계산해서 저장
            x_inv_all = R_all = x_cm_all = None
            if use_coord:
                print(f"  샘플 {si+1}/{len(samples)} x_inv 미리 계산 중...", end="\r", flush=True)
                x_inv_list = []
                R_list     = []
                x_cm_list  = []
                for t in range(T):
                    pos_t          = s['world_pos'][t]
                    x_inv, R, x_cm = compute_data_driven_coords(pos_t)
                    x_inv_list.append(x_inv)
                    R_list.append(R)
                    x_cm_list.append(x_cm)
                x_inv_all = torch.stack(x_inv_list, dim=0)  # (T, N, 3)
                R_all     = torch.stack(R_list,     dim=0)  # (T, 3, 3)
                x_cm_all  = torch.stack(x_cm_list,  dim=0)  # (T, 3)

            self.data.append({
                'world_pos':  s['world_pos'],
                'node_type':  node_type,
                'edge_index': edge_index,
                'pair_idx':   pair_idx,
                'thickness':  thickness,
                'thick_feat': thick_feat,
                'x_inv_all':  x_inv_all,
                'R_all':      R_all,
                'x_cm_all':   x_cm_all,
            })
            for t in range(1, T - 1):
                self.pairs.append((si, t))

        if use_coord:
            print()

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        si, t = self.pairs[idx]
        d     = self.data[si]

        pos_t = d['world_pos'][t].clone()
        if self.training and self.noise_std > 0:
            pos_t = pos_t + torch.randn_like(pos_t) * self.noise_std

        pos_tp1   = d['world_pos'][t + 1]
        target    = (pos_tp1 - pos_t) * self.scale
        node_type = d['node_type']
        nt_onehot = F.one_hot(node_type, num_classes=6).float()
        velocity  = pos_t - d['world_pos'][t - 1]

        obs_mask = (node_type == 5)
        if obs_mask.any():
            obs_pos  = pos_t[obs_mask]
            act_dist = torch.cdist(pos_t, obs_pos).min(dim=1).values.unsqueeze(1)
        else:
            act_dist = torch.zeros(pos_t.shape[0], 1)

        node_feat    = torch.cat([nt_onehot, velocity, act_dist], dim=1)
        edge_index   = d['edge_index']
        src          = pos_t[edge_index[0]]
        dst          = pos_t[edge_index[1]]
        displacement = dst - src
        distance     = displacement.norm(dim=1, keepdim=True)
        edge_feat    = torch.cat([displacement, distance], dim=1)

        item = {
            'node_feat':  node_feat,
            'edge_feat':  edge_feat,
            'edge_index': edge_index,
            'pair_idx':   d['pair_idx'],
            'thickness':  d['thickness'],
            'thick_feat': d['thick_feat'],
            'target':     target,
        }

        # 미리 계산된 x_inv를 타임스텝에 맞게 꺼내오기
        if self.use_coord and d['x_inv_all'] is not None:
            item['x_inv'] = d['x_inv_all'][t]
            item['R']     = d['R_all'][t]
            item['x_cm']  = d['x_cm_all'][t]

        return item


# ── 학습 / 평가 ───────────────────────────────────────────────
def run_step(model, item, use_coord):
    node_feat  = item['node_feat'].to(device)
    edge_feat  = item['edge_feat'].to(device)
    edge_index = item['edge_index'].to(device)
    thick_feat = item['thick_feat'].to(device)
    pair_idx   = item['pair_idx'].to(device)
    thickness  = item['thickness'].to(device)
    target     = item['target'].to(device)

    x_inv = R = x_cm = None
    if use_coord:
        x_inv = item['x_inv'].to(device)
        R     = item['R'].to(device)
        x_cm  = item['x_cm'].to(device)

    pred = model(node_feat, edge_feat, edge_index,
                 thick_feat, pair_idx, thickness,
                 x_inv, R, x_cm)
    return pred, target


def train_epoch(model, optimizer, dataset, use_coord):
    model.train()
    total_loss = 0.0
    for idx in torch.randperm(len(dataset)):
        item = dataset[idx.item()]
        optimizer.zero_grad()
        pred, target = run_step(model, item, use_coord)
        loss = F.mse_loss(pred, target)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        total_loss += loss.item()
    return total_loss / len(dataset)


@torch.no_grad()
def evaluate(model, dataset, use_coord):
    model.eval()
    total_rmse = total_mae = ss_res = ss_tot = 0.0
    for idx in range(len(dataset)):
        item         = dataset[idx]
        pred, target = run_step(model, item, use_coord)
        diff         = pred - target
        total_rmse  += diff.pow(2).mean().sqrt().item()
        total_mae   += diff.abs().mean().item()
        ss_res      += diff.pow(2).sum().item()
        ss_tot      += (target - target.mean()).pow(2).sum().item()
    n = len(dataset)
    return total_rmse/n, total_mae/n, 1 - ss_res/(ss_tot + 1e-8)


# ── 체크포인트 저장 / 불러오기 ────────────────────────────────
def save_checkpoint(exp_name, epoch, model, optimizer, scheduler,
                    best_metrics, tau_history, results):
    path = os.path.join(SAVE_DIR, f'{exp_name}_checkpoint.pt')
    torch.save({
        'epoch':        epoch,
        'model':        model.state_dict(),
        'optimizer':    optimizer.state_dict(),
        'scheduler':    scheduler.state_dict(),
        'best_metrics': best_metrics,
        'tau_history':  tau_history,
        'results':      results,
    }, path)
    print(f"  [체크포인트 저장] epoch {epoch+1}")


def load_checkpoint(exp_name, model, optimizer, scheduler):
    path = os.path.join(SAVE_DIR, f'{exp_name}_checkpoint.pt')
    if not os.path.exists(path):
        return 0, None, [], {}
    ckpt = torch.load(path, map_location=device)
    model.load_state_dict(ckpt['model'])
    optimizer.load_state_dict(ckpt['optimizer'])
    scheduler.load_state_dict(ckpt['scheduler'])
    print(f"  [체크포인트 로드] epoch {ckpt['epoch']+1}부터 재개")
    return (ckpt['epoch'] + 1,
            ckpt['best_metrics'],
            ckpt['tau_history'],
            ckpt['results'])


# ── 메인 ──────────────────────────────────────────────────────
def main():
    train_samples = load_dataset(DATA_DIR, 'train', max_samples=200)
    val_samples   = load_dataset(DATA_DIR, 'valid', max_samples=50)

    # 타임스텝별 PCA 주축 변화 확인
    print("\n타임스텝별 PCA 주축 변화 확인:")
    s0 = train_samples[0]
    for t in [0, 50, 100, 200, 300]:
        pos_t       = s0['world_pos'][t]
        x_inv, R, _ = compute_data_driven_coords(pos_t)
        print(f"  t={t:3d} | R 1번축: [{R[0,0]:.4f}, {R[1,0]:.4f}, {R[2,0]:.4f}]")
    print("→ 타임스텝마다 주축 방향이 달라지면 semantic 불일치 발생!\n")

    EXPERIMENTS = [
        ('x_orig', False, 'A: T-EMNN + x_orig (논문 5.4.3 그대로)'),
        ('x_inv',  True,  'B: T-EMNN + x_inv  (타임스텝마다 PCA 적용)'),
    ]

    RESULTS = {}

    for exp_name, use_coord, exp_desc in EXPERIMENTS:
        print(f"\n{'='*55}")
        print(f"실험: {exp_desc}")
        print('='*55)

        print("Dataset 생성 중...")
        train_ds = DeformingPlateDataset(
            train_samples, use_coord=use_coord,
            noise_std=NOISE_STD, training=True, scale=SCALE)
        val_ds   = DeformingPlateDataset(
            val_samples, use_coord=use_coord,
            noise_std=0.0, training=False, scale=SCALE)
        print("Dataset 생성 완료!")

        model     = TEMNN(use_coord=use_coord, d=d, L=L, alpha=ALPHA).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        scheduler = torch.optim.lr_scheduler.ExponentialLR(optimizer, gamma=0.999)

        start_epoch, best_metrics, tau_history, saved_results = \
            load_checkpoint(exp_name, model, optimizer, scheduler)

        if best_metrics is None:
            best_val_rmse = float('inf')
            best_metrics  = None
        else:
            best_val_rmse = best_metrics[0]

        RESULTS.update(saved_results)

        for epoch in range(start_epoch, epochs):
            train_loss = train_epoch(model, optimizer, train_ds, use_coord)
            scheduler.step()
            tau_val = model.tau.item()
            tau_history.append(tau_val)
            print(f"  epoch {epoch+1:3d} | train_loss {train_loss:.6f} | tau={tau_val:.4f}", flush=True)

            if (epoch + 1) % 5 == 0:
                val_rmse, val_mae, val_r2 = evaluate(model, val_ds, use_coord)
                print(f"  -> val_rmse {val_rmse:.4f} | MAE {val_mae:.4f} | R2 {val_r2:.4f}", flush=True)
                if val_rmse < best_val_rmse:
                    best_val_rmse = val_rmse
                    best_metrics  = (val_rmse, val_mae, val_r2)
                save_checkpoint(exp_name, epoch, model, optimizer, scheduler,
                                best_metrics, tau_history,
                                {exp_desc: best_metrics} if best_metrics else {})

        RESULTS[exp_desc] = best_metrics
        print(f"  최종 tau: {tau_history[-1]:.4f}")
        print(f"  최고: RMSE={best_metrics[0]:.4f}, MAE={best_metrics[1]:.4f}, R2={best_metrics[2]:.4f}")

    # 결과 요약
    print("\n" + "="*60)
    print(f"{'방식':<35} {'RMSE':>8} {'MAE':>8} {'R2':>8}")
    print("="*60)
    for k, (rmse, mae, r2) in RESULTS.items():
        print(f"  {k:<33} {rmse:>8.4f} {mae:>8.4f} {r2:>8.4f}")
    print("="*60)

    keys   = list(RESULTS.keys())
    rmse_a = RESULTS[keys[0]][0]
    rmse_b = RESULTS[keys[1]][0]
    print("\n[결과 해석]")
    if rmse_a < rmse_b:
        print("A(x_orig)가 B(x_inv)보다 좋음")
        print("→ 저자 답변 확인: 타임스텝마다 PCA 적용 시 semantic 불일치로 변형 왜곡 예측!")
    else:
        print("B(x_inv)가 A(x_orig)보다 좋음")
        print("→ 예상과 다른 결과: 추가 분석 필요!")

    # 그래프
    labels = ['A: x_orig\n(논문 그대로)', 'B: x_inv\n(타임스텝 PCA)']
    colors = ['#4472C4', '#FF0000']
    fig, axes = plt.subplots(1, 3, figsize=(12, 5))
    metrics   = ['RMSE (down)', 'MAE (down)', 'R2 (up)']
    for ax, metric, midx in zip(axes, metrics, range(3)):
        vals = [RESULTS[k][midx] for k in keys]
        bars = ax.bar(labels, vals, color=colors, width=0.4)
        ax.set_title(metric, fontsize=12, fontweight='bold')
        for bar, val in zip(bars, vals):
            ax.text(bar.get_x() + bar.get_width()/2,
                    bar.get_height() * 1.01,
                    f'{val:.4f}', ha='center', va='bottom', fontsize=10)
    plt.suptitle('동적 분석: x_orig vs x_inv (타임스텝마다 PCA)', fontsize=12)
    plt.tight_layout()
    plt.savefig('dynamic_pca_comparison.png', dpi=150, bbox_inches='tight')
    print("그래프 저장: dynamic_pca_comparison.png")


if __name__ == '__main__':
    main()
