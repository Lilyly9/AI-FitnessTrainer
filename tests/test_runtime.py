"""Regression tests using synthetic data; no downloaded data or GPU required."""
import sys
import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from data_utils import load_array
from dataset import GestureDataset, create_balanced_sampler
from demo import load_model, _find_model_files
from exercise_classifier import ExerciseClassifier, normalize_sensor_data
from losses import SupervisedContrastiveLoss, TripletLoss, FocalLoss
from model import Gesture1DCNN
from model_v2 import Gesture1DCNN as LegacyGesture1DCNN
from model_v3 import create_model_v3
from rep_counter import RepCounter
from trainer_v3 import EMA, DomainClassifier, train_epoch, validate, create_dataloaders
import trainer_v3


class TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.bn = nn.BatchNorm1d(6)
        self.fc = nn.Linear(6, 2)
        self.calls = 0

    def forward(self, x, return_features=False):
        self.calls += 1
        features = self.bn(x).mean(-1)
        logits = self.fc(features)
        return (logits, features, None) if return_features else logits


class TestDatasetRuntime(unittest.TestCase):
    def test_augmentation_does_not_mutate_source(self):
        x = np.ones((4, 6, 200), dtype=np.float32)
        dataset = GestureDataset.from_arrays(x, np.zeros(4, dtype=np.int64))
        dataset[0]
        np.testing.assert_array_equal(x, 1)

    def test_invalid_shape_and_label_count(self):
        with self.assertRaises(ValueError):
            GestureDataset.from_arrays(np.zeros((4, 6)), np.zeros(4, dtype=int))
        with self.assertRaises(ValueError):
            GestureDataset.from_arrays(np.zeros((4, 6, 200)), np.zeros(3, dtype=int))

    def test_domains_stay_with_samples_after_split_and_sampling(self):
        x = np.repeat(np.arange(40, dtype=np.float32)[:, None, None], 6, axis=1)
        x = np.repeat(x, 200, axis=2)
        y = np.arange(40) % 2
        domains = np.arange(40) % 3
        loader, _, _, _ = create_dataloaders(x, y, x[:8], y[:8], domains=domains)
        ds = loader.dataset
        np.testing.assert_array_equal(ds.d, ds.x[:, 0, 0].astype(int) % 3)
        self.assertEqual(len(ds[0]), 3)

    def test_sampler_accepts_sparse_class_ids(self):
        sampler = create_balanced_sampler([2, 2, 5])
        np.testing.assert_allclose(sampler.weights.numpy(), [0.5, 0.5, 1.0])

    def test_lfs_pointer_has_actionable_error(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'x.npy'
            path.write_text('version https://git-lfs.github.com/spec/v1\n', encoding='ascii')
            with self.assertRaisesRegex(ValueError, 'Git LFS pointer'):
                load_array(path)

    def test_file_loading_and_memory_loading_match(self):
        x = np.ones((3, 6, 200), dtype=np.float32)
        y = np.array([0, 1, 0])
        with tempfile.TemporaryDirectory() as folder:
            xp, yp = Path(folder) / 'x.npy', Path(folder) / 'y.npy'
            np.save(xp, x)
            np.save(yp, y)
            file_ds = GestureDataset(xp, yp, train=False)
            array_ds = GestureDataset.from_arrays(x, y, train=False)
            self.assertTrue(torch.equal(file_ds[1][0], array_ds[1][0]))
            # Windows locks a memory-mapped file until its final reference is released.
            del file_ds


class TestInferenceRuntime(unittest.TestCase):
    def test_unloaded_classifier_reports_error(self):
        with self.assertRaisesRegex(RuntimeError, 'load_models'):
            ExerciseClassifier().classify_window(np.ones((6, 200)))

    def test_stream_processes_each_window_once_and_bounds_buffer(self):
        classifier = ExerciseClassifier(num_classes=2, class_names=['a', 'b'])
        starts = []

        def predict(window):
            starts.append(int(window[0, 0]))
            return 'a', 0, np.array([1.0, 0.0])

        classifier.classify_window = predict
        data = np.repeat(np.arange(5000)[:, None], 6, axis=1)
        chunks = [(data[i:i + 50], False) for i in range(0, len(data), 50)]
        stream = classifier.classify_stream(iter(chunks + [(None, True)]))
        results = []
        for result in stream:
            results.append(result)
            if not result.get('final'):
                self.assertLess(len(classifier._stream_buffer), 200)
        self.assertEqual(starts, list(range(0, 4801, 100)))
        self.assertEqual(sum(r.get('num_windows', 0) for r in results), 49)
        self.assertEqual(results[-1]['class_name'], 'a')
        self.assertIsNone(classifier._stream_buffer)

    def test_segment_batches_match_single_window_predictions(self):
        classifier = ExerciseClassifier(num_classes=2, class_names=['a', 'b'], device='cpu')
        model = Gesture1DCNN(num_classes=2).eval()
        classifier.models = [model]
        data = np.random.default_rng(4).normal(size=(1000, 6)).astype(np.float32)
        expected = [classifier.classify_window(data[s:s + 200].T)[0]
                    for s in range(0, 801, 100)]
        actual = classifier.classify_segment(data, batch_size=4)
        self.assertEqual(actual['window_predictions'], expected)
        self.assertEqual(actual['num_windows'], 9)

    def test_checkpoint_from_current_trainer_loads_in_classifier(self):
        model = create_model_v3('TCN', num_classes=2).eval()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'best_TCN_v3.pth'
            torch.save({'model_state_dict': model.state_dict(), 'model_name': 'TCN',
                        'num_classes': 2, 'class_names': ['a', 'b']}, path)
            self.assertEqual(_find_model_files(folder), [str(path)])
            classifier = ExerciseClassifier(model_dir=folder, device='cpu').load_models()
            data = torch.randn(1, 6, 200)
            with torch.no_grad():
                expected = model(data).softmax(1).numpy()[0]
            _, _, actual = classifier.classify_window(data.numpy()[0])
            np.testing.assert_allclose(actual, expected, atol=1e-6)

    def test_legacy_plain_weights_remain_loadable(self):
        self.assertIs(Gesture1DCNN, LegacyGesture1DCNN)
        model = Gesture1DCNN(num_classes=3).eval()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'best_model.pth'
            torch.save(model.state_dict(), path)
            loaded, _, count = load_model(path, 'cpu')
            self.assertEqual(count, 3)
            sample = torch.randn(1, 6, 200)
            with torch.no_grad():
                torch.testing.assert_close(model(sample), loaded(sample))

    def test_normalization_handles_constant_channels(self):
        data = np.ones((300, 6), dtype=np.float32)
        lo, hi = np.ones(6), np.ones(6)
        normalized, _, _ = normalize_sensor_data(data, lo, hi)
        np.testing.assert_array_equal(normalized, 0)
        np.testing.assert_array_equal(hi, 1)


class TestTrainingRuntime(unittest.TestCase):
    def test_training_checkpoint_and_inference_pipeline(self):
        rng = np.random.default_rng(7)
        x_train = rng.normal(size=(40, 6, 200)).astype(np.float32)
        x_test = rng.normal(size=(8, 6, 200)).astype(np.float32)
        y_train, y_test = np.arange(40) % 2, np.arange(8) % 2
        domains = np.arange(40) % 3 - 1
        meta = {'num_classes': 2, 'class_names': ['a', 'b']}
        data = (x_train, y_train, x_test, y_test, domains, None, meta)
        with tempfile.TemporaryDirectory() as folder, redirect_stdout(io.StringIO()):
            models, results = str(Path(folder) / 'models'), str(Path(folder) / 'results')
            argv = ['trainer_v3.py', '--model', 'Gesture1DCNN', '--epochs', '2',
                    '--batch_size', '8', '--warmup', '1', '--loss', 'combined',
                    '--ema', '--domain_adv']
            with patch.object(trainer_v3, 'load_data_and_meta', return_value=data), \
                    patch.object(trainer_v3, 'MODEL_DIR', models), \
                    patch.object(trainer_v3, 'RESULT_DIR', results), \
                    patch('sys.argv', argv), patch('torch.cuda.is_available', return_value=False):
                trainer_v3.main()
            classifier = ExerciseClassifier(model_dir=models, device='cpu').load_models()
            _, _, probs = classifier.classify_window(x_test[0])
            self.assertTrue(np.isfinite(probs).all())
            self.assertAlmostEqual(float(probs.sum()), 1.0, places=5)
            self.assertTrue((Path(results) / 'classification_report_Gesture1DCNN.txt').exists())

    def test_ema_contains_buffers_and_restores_original_state(self):
        model = TinyModel()
        ema = EMA(model, decay=0.5)
        model(torch.ones(3, 6, 20))
        ema.update()
        original = {k: v.clone() for k, v in model.state_dict().items()}
        ema.apply_shadow()
        TinyModel().load_state_dict(model.state_dict(), strict=True)
        self.assertIn('bn.running_mean', ema.shadow)
        self.assertEqual(ema.shadow['bn.num_batches_tracked'].item(), 1)
        ema.restore()
        for key, value in model.state_dict().items():
            torch.testing.assert_close(value, original[key])
        self.assertFalse(ema.backup)

    def test_validation_uses_one_forward_per_batch(self):
        model = TinyModel()
        ds = TensorDataset(torch.randn(8, 6, 20), torch.arange(8) % 2)
        loader = DataLoader(ds, batch_size=4)
        result = validate(model, loader, nn.CrossEntropyLoss(), 'cpu')
        self.assertEqual(model.calls, 2)
        self.assertEqual(result['features'].shape, (8, 6))

    def test_ema_restored_if_validation_fails(self):
        model = TinyModel()
        ema = EMA(model)
        loader = DataLoader(TensorDataset(torch.randn(2, 6, 20), torch.zeros(2, dtype=torch.long)))
        criterion = Mock(side_effect=RuntimeError('expected'))
        with self.assertRaisesRegex(RuntimeError, 'expected'):
            validate(model, loader, criterion, 'cpu', ema=ema)
        self.assertFalse(ema.backup)

    def test_domain_loss_uses_batch_domain_labels(self):
        model = TinyModel()
        domain_classifier = DomainClassifier(6, hidden_dim=8, num_domains=2)
        optimizer = torch.optim.SGD(list(model.parameters()) + list(domain_classifier.parameters()), lr=0.01)
        x, y, d = torch.randn(8, 6, 20), torch.zeros(8, dtype=torch.long), torch.arange(8) % 2
        domain_loss = Mock(side_effect=nn.CrossEntropyLoss())
        train_epoch(model, DataLoader(TensorDataset(x, y, d), batch_size=4),
                    nn.CrossEntropyLoss(), optimizer, 'cpu',
                    domain_classifier=domain_classifier, domain_criterion=domain_loss)
        torch.testing.assert_close(domain_loss.call_args_list[0].args[1], d[:4])
        self.assertEqual(model.calls, 2)

    def test_weighted_loss_registers_class_weights_as_buffer(self):
        criterion = FocalLoss(weight=torch.ones(2)).to(dtype=torch.float64)
        self.assertEqual(criterion.weight.dtype, torch.float64)

    def test_contrastive_low_temperature_has_finite_gradient(self):
        features = torch.randn(8, 32, requires_grad=True)
        loss = SupervisedContrastiveLoss(temperature=0.001)(features, torch.arange(8) % 2)
        self.assertTrue(torch.isfinite(loss))
        loss.backward()
        self.assertTrue(torch.isfinite(features.grad).all())

    def test_triplet_without_valid_pairs_is_zero(self):
        for labels in (torch.arange(4), torch.zeros(4, dtype=torch.long)):
            features = torch.randn(4, 32, requires_grad=True)
            loss = TripletLoss()(features, labels)
            self.assertEqual(loss.item(), 0)
            loss.backward()
            self.assertTrue(torch.isfinite(features.grad).all())

    def test_semihard_mining_chooses_nearest_valid_negative(self):
        angles = torch.tensor([0.0, 0.2, 0.4, 1.0])
        features = torch.stack((angles.cos(), angles.sin()), dim=1)
        labels = torch.tensor([0, 0, 1, 1])
        margin = 0.8
        distances = (1 - features @ features.T).clamp(min=0)
        expected = []
        for i in range(4):
            positive = max(distances[i, j] for j in range(4) if i != j and labels[i] == labels[j])
            negatives = distances[i, labels != labels[i]]
            semi = negatives[(negatives > positive) & (negatives < positive + margin)]
            negative = semi.min() if len(semi) else negatives.min()
            expected.append(torch.relu(positive - negative + margin))
        torch.testing.assert_close(TripletLoss(margin=margin)(features, labels), torch.stack(expected).mean())


class TestRepCounterRuntime(unittest.TestCase):
    def test_short_signal_does_not_fail_filter_padding(self):
        counter = RepCounter()
        for length in (0, 1, 12, 13, 14, 15, 16):
            count, _, filtered, _ = counter.count_reps(np.ones(length))
            self.assertEqual(count, 0)
            self.assertEqual(len(filtered), length)

    def test_counts_periodic_one_dimensional_signal(self):
        signal = np.sin(np.arange(2000) * 2 * np.pi / 100)
        count, peaks, _, _ = RepCounter(min_peak_distance=70).count_reps(signal)
        self.assertTrue(17 <= count <= 20)
        self.assertTrue(np.all(np.diff(peaks) >= 70))


if __name__ == '__main__':
    unittest.main()
