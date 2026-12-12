import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch import nn

from eval_convnext_tiny import select_severity
from scripts import fedavg_resnet18 as avg, fedbn_resnet18 as bn, fedtta_resnet18 as tta


class ProtocolTests(unittest.TestCase):
    def test_severity(self):
        for level in range(1, 6):
            images, labels = select_severity(range(50000), range(50000), level)
            self.assertEqual(images, range((level - 1) * 10000, level * 10000))
            self.assertEqual(images, labels)
        self.assertEqual(select_severity(range(50000), range(10000), 3)[1], range(10000))
        with self.assertRaises(ValueError):
            select_severity(range(50000), range(50000), 0)

    def test_shortcut_bn_stays_local(self):
        keys = bn.batchnorm_keys(bn.build_model('cpu'))
        weight = 'layer2.0.downsample.1.weight'
        conv = 'layer2.0.downsample.0.weight'
        for suffix in ['weight', 'bias', 'running_mean', 'running_var', 'num_batches_tracked']:
            self.assertIn('layer2.0.downsample.1.' + suffix, keys)
        server = {weight: torch.tensor(7.), conv: torch.tensor(0.)}
        clients = [{k: torch.tensor(v) for k in server} for v in [2., 6.]]
        result = bn.fedavg_excluding_bn(server, clients, [1, 3], keys)
        self.assertEqual(result[weight].item(), 7.)
        self.assertEqual(result[conv].item(), 5.)

    def test_matched_runs(self):
        def build(device):
            return nn.Sequential(nn.BatchNorm2d(3), nn.Flatten(), nn.Linear(12, 10)).to(device)

        torch.manual_seed(1)
        data = [(torch.randn(4, 3, 2, 2), torch.arange(4))]
        initial = build('cpu').state_dict()
        results = []
        with tempfile.TemporaryDirectory() as tmp:
            for runner in (avg, bn, tta):
                folder = Path(tmp) / runner.__name__
                folder.mkdir()
                with patch.object(runner, 'build_model', build), \
                     patch.object(runner, 'get_cifar10_client_loaders', return_value=([data]*3, [4]*3)), \
                     patch.object(runner, 'get_fog_loader', return_value=data), \
                     patch.object(runner, 'new_run', return_value=str(folder)), \
                     patch('torch.cuda.is_available', return_value=False), \
                     patch('torch.load', return_value=initial), \
                     patch('sys.argv', ['test', '--rounds', '2', '--local-epochs', '2']):
                    runner.main()
                rows = [json.loads(line) for line in (folder / 'metrics.jsonl').read_text().splitlines()]
                self.assertEqual([r['round'] for r in rows], [1, 2])
                results.append(torch.load(rows[-1]['checkpoint'], weights_only=True))
            for key, value in results[0].items():
                torch.testing.assert_close(value, results[2][key])
            self.assertEqual(len(results[1]['client_states']), 3)
