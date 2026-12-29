"""
Göğüs Röntgeninde Pnömoni Tespiti - Histogram Yöntemlerinin Karşılaştırılması (HIZLI SÜRÜM)
Model: ResNet50 (transfer learning) | Yöntemler: Orijinal, HE, CLAHE, Germe
"""
import os, glob, random, time, json, pickle
import numpy as np, pandas as pd, cv2
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import torch, torch.nn as nn, torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from torchvision import models
from sklearn.model_selection import train_test_split
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, confusion_matrix, roc_curve)

# ----------------------------- AYARLAR -----------------------------
ROOT = r"C:\Users\HP\OneDrive\Masaüstü\chest_xray"   # <- kendi yolunuz
SEED, IMG, BS, EPOCHS, LR = 42, 224, 32, 8, 1e-4
METHODS = ["Orijinal", "HE", "CLAHE", "Germe"]
OUT = "results"
DEV = "cuda" if torch.cuda.is_available() else "cpu"
MEAN = torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1)
STD = torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1)


def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s); torch.cuda.manual_seed_all(s)


# ----------------------------- VERİ OKUMA -----------------------------
def collect(base, split):
    files, labels = [], []
    for li, cls in enumerate(["NORMAL", "PNEUMONIA"]):
        fs = sorted(glob.glob(os.path.join(base, split, cls, "*.*")))
        files += fs; labels += [li] * len(fs)
    return np.array(files), np.array(labels)


def load_gray(path):
    data = np.fromfile(path, dtype=np.uint8)           # Türkçe karakterli yollar için
    g = cv2.imdecode(data, cv2.IMREAD_GRAYSCALE)
    if g is None:
        raise FileNotFoundError(f"Görüntü okunamadı: {path}")
    return cv2.resize(g, (IMG, IMG), interpolation=cv2.INTER_AREA)


def load_all(files, name):
    t0 = time.time()
    arr = np.stack([load_gray(f) for f in files])
    print(f"{name}: {len(files)} görüntü belleğe alındı ({time.time()-t0:.0f} sn)")
    return arr


# ----------------------------- HİSTOGRAM YÖNTEMLERİ -----------------------------
def apply_method(gray, method):
    if method == "Orijinal":
        return gray
    if method == "HE":
        return cv2.equalizeHist(gray)
    if method == "CLAHE":
        return cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8)).apply(gray)
    if method == "Germe":
        lo, hi = np.percentile(gray, (2, 98))
        out = np.clip((gray.astype(np.float32) - lo) / max(hi - lo, 1e-6), 0, 1)
        return (out * 255).astype(np.uint8)
    raise ValueError(method)


class XrayDS(Dataset):
    """Önceden okunmuş görüntülere yöntemi BİR KEZ uygular; bellekten servis eder."""
    def __init__(self, gray_arr, labels, method):
        self.x = np.stack([apply_method(g, method) for g in gray_arr])
        self.y = np.asarray(labels, dtype=np.int64)
    def __len__(self): return len(self.y)
    def __getitem__(self, i): return torch.from_numpy(self.x[i]), int(self.y[i])


def prep(x, train):
    """GPU'da: uint8 (B,H,W) -> normalize edilmiş (B,3,H,W) + isteğe bağlı artırma."""
    x = x.to(DEV, non_blocking=True).float().div(255).unsqueeze(1).repeat(1, 3, 1, 1)
    if train:
        B = x.size(0)
        ang = (torch.rand(B, device=DEV) * 2 - 1) * (10 * np.pi / 180)
        sc = 1 + (torch.rand(B, device=DEV) * 2 - 1) * 0.05
        tx = (torch.rand(B, device=DEV) * 2 - 1) * 0.1
        ty = (torch.rand(B, device=DEV) * 2 - 1) * 0.1
        c, s = torch.cos(ang) / sc, torch.sin(ang) / sc
        theta = torch.stack([torch.stack([c, -s, tx], 1), torch.stack([s, c, ty], 1)], 1)
        grid = F.affine_grid(theta, list(x.shape), align_corners=False)
        x = F.grid_sample(x, grid, padding_mode="border", align_corners=False)
    return (x - MEAN.to(DEV)) / STD.to(DEV)


# ----------------------------- MODEL -----------------------------
def build_model():
    m = models.resnet50(weights=models.ResNet50_Weights.IMAGENET1K_V2)
    m.fc = nn.Sequential(nn.Dropout(0.3), nn.Linear(m.fc.in_features, 2))
    return m.to(DEV)


@torch.no_grad()
def predict(model, dl, crit):
    model.eval(); P, Y, L = [], [], 0.0
    for x, y in dl:
        x, y = prep(x, False), y.to(DEV)
        with torch.autocast(DEV, enabled=(DEV == "cuda")):
            o = model(x)
        L += crit(o.float(), y).item() * len(y)
        P.append(torch.softmax(o.float(), 1)[:, 1].cpu().numpy()); Y.append(y.cpu().numpy())
    return np.concatenate(P), np.concatenate(Y), L / len(dl.dataset)


def train_one(method, G, ys):
    seed_all(SEED)
    G_tr, G_va, G_te = G
    y_tr, y_va, y_te = ys
    mk = lambda g, y, sh: DataLoader(XrayDS(g, y, method), batch_size=BS, shuffle=sh,
                                     num_workers=0, pin_memory=(DEV == "cuda"))
    tr, va, te = mk(G_tr, y_tr, True), mk(G_va, y_va, False), mk(G_te, y_te, False)

    cw = torch.tensor(len(y_tr) / (2 * np.bincount(y_tr)), dtype=torch.float32).to(DEV)
    crit = nn.CrossEntropyLoss(weight=cw)
    model = build_model()
    opt = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=1e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS)
    scaler = torch.amp.GradScaler(DEV, enabled=(DEV == "cuda"))
    hist = dict(train_loss=[], val_loss=[], train_acc=[], val_acc=[])
    best, best_state, t0 = 1e9, None, time.time()
    for ep in range(EPOCHS):
        model.train(); tl, tc = 0.0, 0
        for x, y in tr:
            x, y = prep(x, True), y.to(DEV)
            opt.zero_grad()
            with torch.autocast(DEV, enabled=(DEV == "cuda")):
                o = model(x); loss = crit(o.float(), y)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update()
            tl += loss.item() * len(y); tc += (o.argmax(1) == y).sum().item()
        sch.step()
        p, y_v, vl = predict(model, va, crit)
        hist["train_loss"].append(tl / len(tr.dataset)); hist["train_acc"].append(tc / len(tr.dataset))
        hist["val_loss"].append(vl); hist["val_acc"].append(accuracy_score(y_v, p > 0.5))
        print(f"[{method}] ep {ep+1}/{EPOCHS} | loss {hist['train_loss'][-1]:.4f} | "
              f"val_loss {vl:.4f} | val_acc {hist['val_acc'][-1]:.4f} | {time.time()-t0:.0f} sn", flush=True)
        if vl < best:
            best = vl; best_state = {k: v.clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    p, y_t, _ = predict(model, te, crit)
    pred = (p > 0.5).astype(int)
    res = dict(Yöntem=method,
               Accuracy=accuracy_score(y_t, pred), Precision=precision_score(y_t, pred),
               Recall=recall_score(y_t, pred), Specificity=recall_score(y_t, pred, pos_label=0),
               F1=f1_score(y_t, pred), AUC=roc_auc_score(y_t, p),
               Süre_dk=(time.time() - t0) / 60)
    return res, hist, confusion_matrix(y_t, pred), roc_curve(y_t, p)


def entropy(g):
    h = np.bincount(g.ravel(), minlength=256) / g.size; h = h[h > 0]
    return -(h * np.log2(h)).sum()


def table_png(d, title, path, highlight=True):
    fig, ax = plt.subplots(figsize=(1.6 * (len(d.columns) + 1), 0.7 * (len(d) + 2))); ax.axis("off")
    t = ax.table(cellText=d.reset_index().values, colLabels=[d.index.name] + list(d.columns),
                 loc="center", cellLoc="center"); t.scale(1, 1.6); ax.set_title(title, pad=12)
    if highlight:
        for j, col in enumerate(d.columns):
            if col != "Süre_dk":
                t[int(d[col].values.argmax()) + 1, j + 1].set_facecolor("#c8f7c5")
    plt.savefig(path, dpi=150, bbox_inches="tight"); plt.close()


# ----------------------------- ANA AKIŞ -----------------------------
def main():
    os.makedirs(OUT, exist_ok=True)
    seed_all(SEED)
    print("Cihaz:", DEV, "|", torch.cuda.get_device_name(0) if DEV == "cuda" else "")

    cands = glob.glob(os.path.join(ROOT, "**", "train"), recursive=True)
    base = os.path.dirname(sorted(cands, key=len)[0])
    X_all, y_all = collect(base, "train")
    X_te, y_te = collect(base, "test")
    X_tr, X_va, y_tr, y_va = train_test_split(X_all, y_all, test_size=0.15,
                                              stratify=y_all, random_state=SEED)
    print(f"Train {len(X_tr)} | Val {len(X_va)} | Test {len(X_te)}")
    print("Sınıf dağılımı (train):", np.bincount(y_tr), "(NORMAL, PNEUMONIA)")

    # Tüm görüntüler BİR KEZ okunur (en yavaş adım)
    G_tr = load_all(X_tr, "Train"); G_va = load_all(X_va, "Val"); G_te = load_all(X_te, "Test")
    G, ys = (G_tr, G_va, G_te), (y_tr, y_va, y_te)

    results, hists, cms, rocs = [], {}, {}, {}
    for m in METHODS:
        pk = f"{OUT}/partial_{m}.pkl"
        if os.path.exists(pk):
            r, h, cm, rc = pickle.load(open(pk, "rb"))
            print(f"[{m}] daha önce tamamlanmış, dosyadan yüklendi.")
        else:
            r, h, cm, rc = train_one(m, G, ys)
            pickle.dump((r, h, cm, rc), open(pk, "wb"))
        results.append(r); hists[m] = h; cms[m] = cm; rocs[m] = rc

    df = pd.DataFrame(results).set_index("Yöntem").round(4)
    df.to_csv(f"{OUT}/sonuc_tablosu.csv", encoding="utf-8-sig")
    json.dump(hists, open(f"{OUT}/egitim_gecmisi.json", "w"))
    print("\n", df)

    # Görsel 1: örnek görüntü + histogramlar
    g_norm = G_te[int(np.where(y_te == 0)[0][0])]; g_pne = G_te[int(np.where(y_te == 1)[0][0])]
    fig, ax = plt.subplots(4, 4, figsize=(16, 14))
    for r_, (g, nm) in enumerate([(g_norm, "NORMAL"), (g_pne, "PNEUMONIA")]):
        for c, m in enumerate(METHODS):
            o = apply_method(g, m)
            ax[r_*2, c].imshow(o, cmap="gray", vmin=0, vmax=255); ax[r_*2, c].set_title(f"{nm} - {m}"); ax[r_*2, c].axis("off")
            ax[r_*2+1, c].hist(o.ravel(), bins=256, range=(0, 255), color="steelblue")
            ax[r_*2+1, c].set_title("Histogram"); ax[r_*2+1, c].set_xlabel("Piksel değeri")
    plt.tight_layout(); plt.savefig(f"{OUT}/1_ornek_ve_histogramlar.png", dpi=150); plt.close()

    # Görsel 2: eğitim eğrileri
    fig, ax = plt.subplots(1, 3, figsize=(18, 5))
    for m in METHODS:
        ax[0].plot(hists[m]["train_loss"], label=m); ax[1].plot(hists[m]["val_loss"], label=m)
        ax[2].plot(hists[m]["val_acc"], label=m)
    for a, t in zip(ax, ["Eğitim Kaybı", "Doğrulama Kaybı", "Doğrulama Doğruluğu"]):
        a.set_title(t); a.set_xlabel("Epoch"); a.grid(alpha=.3); a.legend()
    plt.tight_layout(); plt.savefig(f"{OUT}/2_egitim_egrileri.png", dpi=150); plt.close()

    # Görsel 3: metrik bar grafiği
    cols = ["Accuracy", "Precision", "Recall", "Specificity", "F1", "AUC"]
    ax = df[cols].plot(kind="bar", figsize=(12, 6), rot=0, ylim=(max(0, df[cols].values.min() - .05), 1.0))
    ax.set_title("Test Seti Performansı - Histogram Yöntemlerinin Karşılaştırması"); ax.grid(axis="y", alpha=.3)
    ax.legend(loc="lower right", ncol=3)
    plt.tight_layout(); plt.savefig(f"{OUT}/3_metrik_karsilastirma.png", dpi=150); plt.close()

    # Görsel 4: karışıklık matrisleri
    fig, ax = plt.subplots(1, 4, figsize=(20, 4.5))
    for a, m in zip(ax, METHODS):
        sns.heatmap(cms[m], annot=True, fmt="d", cmap="Blues", cbar=False, ax=a,
                    xticklabels=["NORMAL", "PNEUMONIA"], yticklabels=["NORMAL", "PNEUMONIA"])
        a.set_title(m); a.set_xlabel("Tahmin"); a.set_ylabel("Gerçek")
    plt.tight_layout(); plt.savefig(f"{OUT}/4_karisiklik_matrisleri.png", dpi=150); plt.close()

    # Görsel 5: ROC
    plt.figure(figsize=(7, 6))
    for m in METHODS:
        fpr, tpr, _ = rocs[m]; plt.plot(fpr, tpr, label=f"{m} (AUC={df.loc[m,'AUC']:.3f})")
    plt.plot([0, 1], [0, 1], "k--"); plt.xlabel("FPR"); plt.ylabel("TPR"); plt.title("ROC Eğrileri")
    plt.legend(); plt.grid(alpha=.3); plt.tight_layout(); plt.savefig(f"{OUT}/5_roc.png", dpi=150); plt.close()

    # Tablo 2: görüntü kalite istatistikleri
    idx = np.random.RandomState(SEED).choice(len(G_te), min(200, len(G_te)), replace=False)
    rows = []
    for m in METHODS:
        ims = [apply_method(G_te[i], m) for i in idx]
        rows.append(dict(Yöntem=m, Ort_Parlaklık=np.mean([i.mean() for i in ims]),
                         Kontrast_Std=np.mean([i.std() for i in ims]),
                         Entropi=np.mean([entropy(i) for i in ims])))
    qdf = pd.DataFrame(rows).set_index("Yöntem").round(3)
    qdf.to_csv(f"{OUT}/goruntu_kalite_tablosu.csv", encoding="utf-8-sig")

    table_png(df, "Test Sonuçları (yeşil = en iyi)", f"{OUT}/6_sonuc_tablosu.png")
    table_png(qdf, "Görüntü İstatistikleri (200 test görüntüsü ortalaması)", f"{OUT}/7_kalite_tablosu.png", highlight=False)

    best = df["F1"].idxmax()
    print(f"\n>>> F1 skoruna göre en başarılı yöntem: {best}  (F1={df.loc[best,'F1']})")
    print("Tüm çıktılar:", os.path.abspath(OUT))


if __name__ == "__main__":
    main()