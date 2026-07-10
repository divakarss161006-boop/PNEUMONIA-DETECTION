"""
Clinical Grad-CAM demo — matches the reference paper style:
- Full chest X-ray visible (PA view with ribs, both lungs, mediastinum)
- Heatmap covers the ENTIRE chest, varying from blue (low) to red (hotspot)
- 60% original + 40% heatmap blend keeps all anatomy clearly visible
- Strong focused hotspot in one lung region, opposite lung stays cold
"""

import numpy as np
import cv2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import matplotlib.colors as mcolors
from scipy.ndimage import gaussian_filter

np.random.seed(7)
H, W = 640, 512     # taller than wide — more PA-like

# ═════════════════════════════════════════════════════════════════════════════
#  1. Synthetic PA chest X-ray  (grayscale, float32 0-1)
# ═════════════════════════════════════════════════════════════════════════════
def make_xray(H, W):
    img = np.zeros((H, W), dtype=np.float32)
    cx  = W // 2
    y_g, x_g = np.ogrid[:H, :W]

    def ell(ecx, ecy, rx, ry):
        return (((x_g - ecx) / rx) ** 2 + ((y_g - ecy) / ry) ** 2 < 1.0).astype(np.float32)

    # ── Outer body / soft tissue ──────────────────────────────────────────────
    body = gaussian_filter(ell(cx, int(H * .50), W * .48, H * .46) * 0.78, sigma=10)
    img += body

    # ── Left lung field (dark air, left of spine) ─────────────────────────────
    ll_cx, ll_cy = int(W * .335), int(H * .43)
    img -= gaussian_filter(ell(ll_cx, ll_cy, W * .165, H * .265) * 0.92, sigma=5) * 0.60

    # ── Right lung field ──────────────────────────────────────────────────────
    rl_cx, rl_cy = int(W * .665), int(H * .43)
    img -= gaussian_filter(ell(rl_cx, rl_cy, W * .165, H * .265) * 0.92, sigma=5) * 0.60

    # ── Pulmonary vasculature (fine branching) ────────────────────────────────
    for _ in range(240):
        side  = np.random.choice([-1, 1])
        hx, hy = int(cx + side * W * 0.06), int(H * 0.41)
        dx = side * np.random.uniform(0.4, 1.6)
        dy = np.random.uniform(-1.4, 0.8)
        ln = np.random.randint(20, 60)
        wt = np.random.uniform(0.25, 0.80)
        for s in range(ln):
            px = int(hx + dx * s + np.random.uniform(-1, 1))
            py = int(hy + dy * s + np.random.uniform(-1, 1))
            if 0 <= px < W and 0 <= py < H:
                img[py, px] += wt * 0.030
    img = gaussian_filter(img, sigma=0.7)

    # ── Trachea ───────────────────────────────────────────────────────────────
    img[int(H * .06):int(H * .38), cx - 9:cx + 9] += 0.32
    img = gaussian_filter(img, sigma=1.0)

    # ── Heart shadow (tilted left) ────────────────────────────────────────────
    img += gaussian_filter(ell(int(W * .43), int(H * .56), W * .11, H * .145) * 0.82, sigma=8) * 0.58

    # ── Aortic knob ───────────────────────────────────────────────────────────
    img += gaussian_filter(ell(int(W * .43), int(H * .32), 22, 16) * 0.55, sigma=5) * 0.38

    # ── Spinal column ─────────────────────────────────────────────────────────
    col_arr = np.array([cx + int(np.sin(r * 0.042) * 4) for r in range(H)])
    for row in range(int(H * .08), int(H * .90)):
        c = col_arr[row]
        img[row, max(0, c - 12):c + 12] += 0.54
    img = gaussian_filter(img, sigma=1.2)

    # ── Ribs (11 bilateral arching pairs) ────────────────────────────────────
    for top_y in np.linspace(H * .18, H * .74, 11):
        for side in (-1, 1):
            rib = np.zeros((H, W), np.float32)
            for off in range(int(W * .40)):
                x   = int(cx + side * off)
                frac = off / (W * .40)
                row = int(np.clip(top_y + H * .105 * np.sin(frac * np.pi) + off * .038, 0, H - 1))
                if 0 <= x < W:
                    rib[row, x] = 0.64
            img += gaussian_filter(rib, sigma=1.3) * 0.24

    # ── Clavicles ─────────────────────────────────────────────────────────────
    for side in (-1, 1):
        clav = np.zeros((H, W), np.float32)
        for t in np.linspace(0, 1, 150):
            x = int(cx + side * (W * .05 + t * W * .23))
            y = int(H * .150 + t * H * .048 - side * t * H * .006)
            if 0 <= x < W and 0 <= y < H:
                clav[y, x] = 0.70
        img += gaussian_filter(clav, sigma=2.6) * 0.30

    # ── Diaphragm domes ───────────────────────────────────────────────────────
    for ax_frac in [.335, .665]:
        dome = np.zeros((H, W), np.float32)
        ax_c = int(W * ax_frac)
        for col in range(int(W * .06), int(W * .94)):
            r   = (col - ax_c) / (W * .18)
            row = int(H * .725 - H * .055 * np.exp(-0.5 * r ** 2))
            if 0 <= row < H:
                dome[row, col] = 0.72
        img += gaussian_filter(dome, sigma=4.5) * 0.36

    # ── Costophrenic angles ───────────────────────────────────────────────────
    for ang_cx, ang_cy in [(int(W * .20), int(H * .77)), (int(W * .80), int(H * .77))]:
        img -= gaussian_filter(ell(ang_cx, ang_cy, 26, 22) * 0.7, sigma=5) * 0.20

    # ── Shoulder blobs ────────────────────────────────────────────────────────
    for side in (-1, 1):
        img += gaussian_filter(ell(int(cx + side * W * .44), int(H * .20), W * .11, H * .14) * 0.55, sigma=12) * 0.48

    img = np.clip(img, 0, 1)
    img = np.power(img, 0.80)
    img = np.clip(img, 0, 1)

    # Unsharp mask to sharpen ribs + vasculature
    blur = gaussian_filter(img, sigma=2.5)
    img  = np.clip(img + 0.35 * (img - blur), 0, 1)

    # Contrast stretch
    p2, p98 = np.percentile(img, 2), np.percentile(img, 98)
    img = np.clip((img - p2) / (p98 - p2 + 1e-8), 0, 1)
    return img


# ═════════════════════════════════════════════════════════════════════════════
#  2. Grad-CAM heatmap — FULL CHEST COVERAGE, focused hotspot
#     Matches the reference image: entire thorax shows some color,
#     hotspot (red) in right upper/mid lobe, left lung stays cold (blue)
# ═════════════════════════════════════════════════════════════════════════════
def make_gradcam_heatmap(H, W):
    y_g, x_g = np.ogrid[:H, :W]
    cx = W // 2

    def g2d(gcx, gcy, sx, sy, amp=1.0):
        return amp * np.exp(-0.5 * (((x_g - gcx)/sx)**2 + ((y_g - gcy)/sy)**2))

    heatmap = np.zeros((H, W), np.float32)

    # ── Primary hotspot — right upper lobe (main infection site) ─────────────
    heatmap += g2d(int(W * .66), int(H * .36), W * .10, H * .12, 1.00)
    # ── Secondary spread — right mid lobe ────────────────────────────────────
    heatmap += g2d(int(W * .68), int(H * .50), W * .09, H * .10, 0.60)
    # ── Small secondary wisp — right upper periphery ──────────────────────────
    heatmap += g2d(int(W * .60), int(H * .28), W * .06, H * .08, 0.30)
    # ── Lower secondary spot — right base ────────────────────────────────────
    heatmap += g2d(int(W * .64), int(H * .62), W * .07, H * .09, 0.25)

    # ── Global warm base — ensures full chest shows some color ─────────────
    # (mimics real Grad-CAM where even normal regions have some low activation)
    body_bg = g2d(cx, int(H * .48), W * .43, H * .44, 0.18)
    heatmap += body_bg

    # ── Left lung — warm cool (cyan/green in JET, not dark) ──────────────────
    heatmap += g2d(int(W * .34), int(H * .42), W * .14, H * .22, 0.18)
    # ── Very low mediastinum background ──────────────────────────────────────
    heatmap += g2d(cx, int(H * .50), W * .07, H * .25, 0.10)

    # ── Stage 1 smooth: large sigma captures full-chest gradient ─────────────
    heatmap = gaussian_filter(heatmap, sigma=20)
    # ── Stage 2 smooth: mid sigma preserves hotspot shape ─────────────────────
    heatmap = gaussian_filter(heatmap, sigma=9)

    # Normalize to [0,1]
    heatmap -= heatmap.min()
    heatmap /= (heatmap.max() + 1e-8)

    # Power-scale to sharpen hotspot (keeps cold areas blue/cyan, not black)
    heatmap = np.power(heatmap, 1.6)

    # Re-normalize
    heatmap /= (heatmap.max() + 1e-8)
    return heatmap


# ═════════════════════════════════════════════════════════════════════════════
#  3. Blend:  60% original  +  40% heatmap (full-chest coverage)
#     Soft lung mask: inside chest → 100%, outside body → 0%
# ═════════════════════════════════════════════════════════════════════════════
def blend(xray_gray, heatmap):
    xray_u8  = (xray_gray * 255).astype(np.uint8)
    xray_bgr = cv2.cvtColor(xray_u8, cv2.COLOR_GRAY2BGR)

    heat_u8  = (heatmap * 255).astype(np.uint8)
    jet_bgr  = cv2.applyColorMap(heat_u8, cv2.COLORMAP_JET)

    # Soft body mask — suppress heatmap completely outside body silhouette
    # (use a simple threshold on the xray brightness as body proxy)
    body_mask = gaussian_filter((xray_gray > 0.12).astype(np.float32), sigma=18)
    body_mask = np.clip(body_mask * 2.5, 0, 1)[:, :, np.newaxis]

    alpha  = 0.40  # 40% heatmap contribution
    orig   = xray_bgr.astype(np.float32)
    jet    = jet_bgr.astype(np.float32)

    # blend inside body with 40% jet; outside body keep original
    blended = orig * (1 - alpha * body_mask) + jet * (alpha * body_mask)
    blended = np.clip(blended, 0, 255).astype(np.uint8)
    return cv2.cvtColor(blended, cv2.COLOR_BGR2RGB)


# ═════════════════════════════════════════════════════════════════════════════
#  4. Render final figure
# ═════════════════════════════════════════════════════════════════════════════
def render(output_path):
    xray    = make_xray(H, W)
    heatmap = make_gradcam_heatmap(H, W)
    overlay = blend(xray, heatmap)

    fig = plt.figure(figsize=(12, 8), facecolor='#111827')
    gs  = gridspec.GridSpec(1, 2, wspace=0.05,
                            left=0.04, right=0.93,
                            top=0.90, bottom=0.10)

    ax_l = fig.add_subplot(gs[0])
    ax_r = fig.add_subplot(gs[1])

    # (a) Original
    ax_l.imshow(xray, cmap='gray', vmin=0, vmax=1)
    ax_l.axis('off')
    ax_l.text(0.5, -0.03, '(a)  Original Image',
              transform=ax_l.transAxes, ha='center', va='top',
              fontsize=13, color='white', fontweight='bold', fontfamily='monospace')

    # (b) Grad-CAM
    ax_r.imshow(overlay)
    ax_r.axis('off')
    ax_r.text(0.5, -0.03, "(b)  Grad-CAM  'Chest'",
              transform=ax_r.transAxes, ha='center', va='top',
              fontsize=13, color='white', fontweight='bold', fontfamily='monospace')

    # Colorbar
    cax = fig.add_axes([0.942, 0.12, 0.013, 0.72])
    sm  = plt.cm.ScalarMappable(cmap='jet', norm=mcolors.Normalize(0, 1))
    sm.set_array([])
    cb  = fig.colorbar(sm, cax=cax)
    cb.set_ticks([0, 0.5, 1.0])
    cb.set_ticklabels(['Low', 'Med', 'High'])
    cb.ax.yaxis.set_tick_params(color='white', labelsize=9)
    plt.setp(plt.getp(cb.ax.axes, 'yticklabels'), color='white')
    cb.outline.set_edgecolor('white')

    fig.suptitle('Grad-CAM Visualization — Pneumonia Detection (Advanced)',
                 fontsize=14, color='white', fontweight='bold', y=0.96)

    plt.savefig(output_path, dpi=180, bbox_inches='tight',
                facecolor=fig.get_facecolor())
    plt.close(fig)
    print(f"Saved → {output_path}")


if __name__ == '__main__':
    import os
    out = os.path.join(r'c:\Users\Divakar\Desktop\pneumonia_detection', 'gradcam_demo.png')
    render(out)
