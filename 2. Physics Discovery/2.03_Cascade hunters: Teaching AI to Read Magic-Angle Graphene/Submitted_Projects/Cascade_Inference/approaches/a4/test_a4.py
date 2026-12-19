"""Unit tests for A4 features, gradients, auxiliary coupling, determinism, and worker interface."""
from pathlib import Path
import tempfile
import unittest

import numpy as np
from scipy.optimize import check_grad

from evaluation.protocol import validate
from src.synthetic import training

try:
    from features import (
        FEATURE_DIM,
        R_VALUES,
        child_rng,
        extract_features,
        extract_masked_features,
        load_vocabulary,
        r_to_idx,
        sample_perturbation,
        standardize_u,
        triple_to_class_idx,
    )
    from method import build
    from models import (
        _init_classifier,
        _init_regressor,
        classifier_loss_and_grad,
        fit_classifier,
        fit_regressor,
        load_artifact,
        regressor_loss_and_grad,
        save_artifact,
    )
except ImportError:
    from approaches.a4.features import (
        FEATURE_DIM,
        R_VALUES,
        child_rng,
        extract_features,
        extract_masked_features,
        load_vocabulary,
        r_to_idx,
        sample_perturbation,
        standardize_u,
        triple_to_class_idx,
    )
    from approaches.a4.method import build
    from approaches.a4.models import (
        _init_classifier,
        _init_regressor,
        classifier_loss_and_grad,
        fit_classifier,
        fit_regressor,
        load_artifact,
        regressor_loss_and_grad,
        save_artifact,
    )


class TestA4Pipeline(unittest.TestCase):
    def test_vocabulary_and_rng_determinism(self):
        vocab, r_vals = load_vocabulary()
        self.assertEqual(vocab.shape, (86, 3))
        self.assertEqual(r_vals, R_VALUES)
        self.assertEqual(len({tuple(row) for row in vocab}), 86)
        # Verify strictly lexical ordering
        self.assertEqual([tuple(row) for row in vocab], sorted([tuple(row) for row in vocab]))
        # Deterministic child RNG
        u1 = sample_perturbation(7, base_seed=4101, role="train_aug")
        u2 = sample_perturbation(7, base_seed=4101, role="train_aug")
        u3 = sample_perturbation(8, base_seed=4101, role="train_aug")
        self.assertEqual(u1, u2)
        self.assertNotEqual(u1, u3)

    def test_feature_support_replay_and_dimensions(self):
        s0, l0 = training(0)
        s0_rep, l0_rep = training(0)
        self.assertEqual(l0, l0_rep)
        np.testing.assert_array_equal(s0["didv"], s0_rep["didv"])
        feats = []
        for idx in range(12):
            sample, _ = training(idx)
            f0 = extract_features(sample["bias"], sample["gate"], sample["didv"], verify_support=True)
            b, a, d = sample_perturbation(idx, base_seed=4101, role="train_aug")
            f1 = extract_features(
                sample["bias"], sample["gate"], sample["didv"], b=b, a=a, d=d, verify_support=True
            )
            self.assertEqual(f0.shape, (FEATURE_DIM,))
            self.assertEqual(f1.shape, (FEATURE_DIM,))
            self.assertTrue(np.isfinite(f0).all() and np.isfinite(f1).all())
            feats.append(f0)
        mu_x = np.mean(feats, axis=0)
        for mode in ("narrow_21V", "oneside_pos"):
            fm = extract_masked_features(s0["bias"], s0["gate"], s0["didv"], mu_x, mode)
            self.assertEqual(fm.shape, (FEATURE_DIM,))
            self.assertTrue(np.isfinite(fm).all())

    def test_analytic_gradients_match_finite_differences(self):
        rng = child_rng(31, "grad_test", 0, 0)
        n, d_in, h_dim, b_dim, k = 6, 5, 4, 3, 7
        Z_o = rng.normal(size=(n, d_in))
        Z_p = rng.normal(size=(n, d_in))
        y = rng.integers(0, k, size=n)
        U = rng.normal(size=(n, 3))

        # Direct classifier
        th_dir = _init_classifier(31, d_in, h_dim, b_dim, k, has_aux=False)
        err_dir = check_grad(
            lambda v: classifier_loss_and_grad(v, Z_o, y, d_in, h_dim, b_dim, k)[0],
            lambda v: classifier_loss_and_grad(v, Z_o, y, d_in, h_dim, b_dim, k)[1],
            th_dir,
        )
        self.assertLess(err_dir, 1e-6)

        # Joint classifier (paired + aux)
        th_jnt = _init_classifier(31, d_in, h_dim, b_dim, k, has_aux=True)
        err_jnt = check_grad(
            lambda v: classifier_loss_and_grad(
                v, Z_o, y, d_in, h_dim, b_dim, k, Z_pert=Z_p, U_std=U, alpha=0.5, has_aux=True
            )[0],
            lambda v: classifier_loss_and_grad(
                v, Z_o, y, d_in, h_dim, b_dim, k, Z_pert=Z_p, U_std=U, alpha=0.5, has_aux=True
            )[1],
            th_jnt,
        )
        self.assertLess(err_jnt, 1e-6)

        # Regressor (paired Huber + CE)
        t_targets = rng.normal(size=(n, 2))
        y_r = rng.integers(0, 3, size=n)
        th_reg = _init_regressor(31, d_in, h_dim, b_dim)
        err_reg = check_grad(
            lambda v: regressor_loss_and_grad(v, Z_o, t_targets, y_r, d_in, h_dim, b_dim, Z_pert=Z_p)[0],
            lambda v: regressor_loss_and_grad(v, Z_o, t_targets, y_r, d_in, h_dim, b_dim, Z_pert=Z_p)[1],
            th_reg,
        )
        self.assertLess(err_reg, 1e-6)

    def test_aux_supervision_changes_shared_weights_and_alpha_zero_matches(self):
        vocab, _ = load_vocabulary()
        rng = child_rng(31, "aux_coupling", 0, 0)
        n = 18
        X_o = rng.normal(size=(n, FEATURE_DIM))
        U = rng.normal(size=(n, 3))
        # Inject synthetic perturbation signal so aux head learns strongly
        X_p = X_o + U @ rng.normal(scale=0.3, size=(3, FEATURE_DIM))
        y = rng.integers(0, 86, size=n)

        m_aug = fit_classifier(
            X_o, y, vocab, seed=31, X_pert=X_p, alpha=0.0, pca_dim=10, hidden_dim=16, bottleneck_dim=8, maxiter=25
        )
        m_jnt0 = fit_classifier(
            X_o,
            y,
            vocab,
            seed=31,
            X_pert=X_p,
            U_std=U,
            alpha=0.0,
            pca_dim=10,
            hidden_dim=16,
            bottleneck_dim=8,
            maxiter=25,
            include_aux_head=True,
        )
        m_jnt = fit_classifier(
            X_o,
            y,
            vocab,
            seed=31,
            X_pert=X_p,
            U_std=U,
            alpha=0.5,
            pca_dim=10,
            hidden_dim=16,
            bottleneck_dim=8,
            maxiter=25,
        )
        for key in ("W0", "W1", "b1", "W2", "b2", "Wy", "by"):
            np.testing.assert_allclose(m_aug[key], m_jnt0[key], atol=1e-12)
        shared_diff = sum(np.linalg.norm(m_jnt[k] - m_aug[k]) for k in ("W0", "W1", "W2"))
        self.assertGreater(shared_diff, 1e-3)

    def test_artifact_roundtrip_and_order_invariance(self):
        vocab, _ = load_vocabulary()
        samples, X_o, X_p, U_std, y, thetas, epsilons, y_r = [], [], [], [], [], [], [], []
        for idx in range(12):
            sample, label = training(idx)
            for arr in sample.values():
                arr.flags.writeable = False
            samples.append(sample)
            X_o.append(extract_features(sample["bias"], sample["gate"], sample["didv"], verify_support=True))
            b, a, d = sample_perturbation(idx, base_seed=4101, role="train_aug")
            X_p.append(
                extract_features(sample["bias"], sample["gate"], sample["didv"], b=b, a=a, d=d, verify_support=True)
            )
            U_std.append(standardize_u((b, a, d)))
            y.append(triple_to_class_idx(vocab, label["theta"], label["eps"], label["w0w1"]))
            thetas.append(label["theta"])
            epsilons.append(label["eps"])
            y_r.append(r_to_idx(label["w0w1"]))

        X_o = np.stack(X_o)
        X_p = np.stack(X_p)
        U_std = np.stack(U_std)

        m_cls = fit_classifier(
            X_o, y, vocab, seed=31, X_pert=X_p, U_std=U_std, alpha=0.5, pca_dim=8, hidden_dim=16, bottleneck_dim=8, maxiter=20
        )
        m_reg = fit_regressor(
            X_o, thetas, epsilons, y_r, vocab, seed=31, X_pert=X_p, pca_dim=8, hidden_dim=16, bottleneck_dim=8, maxiter=20
        )

        with tempfile.TemporaryDirectory() as tmp:
            for name, model in [("cls.npz", m_cls), ("reg.npz", m_reg)]:
                p = Path(tmp) / name
                save_artifact(p, model)
                reloaded = load_artifact(p)
                self.assertEqual(reloaded["mode"], model["mode"])
                predict = build({"artifact": name}, 31, {name: p})
                fwd = [predict(s) for s in samples[:4]]
                rev = [predict(s) for s in reversed(samples[:4])]
                rep = [predict(s) for s in samples[:4]]
                self.assertEqual(fwd, list(reversed(rev)))
                self.assertEqual(fwd, rep)
                validate(fwd, ["a", "b", "c", "d"])
                for row in fwd:
                    for val in row.values():
                        self.assertIs(type(val), float)


if __name__ == "__main__":
    unittest.main()
