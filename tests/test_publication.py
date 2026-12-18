"""Verify publication links and the provenance of both embedded timelines."""
import hashlib
import json
from pathlib import Path
import re
import unittest

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'results'


def record(name):
    return json.loads((RESULTS / name).read_bytes())


class PublicationTest(unittest.TestCase):
    def test_summary_and_capture(self):
        digest = hashlib.sha256((RESULTS / 'summary.json').read_bytes()).hexdigest()
        for name, field in [('comparison', 'summary_sha256'), ('verification', 'summary_sha256'),
                            ('delta', 'current_sha'), ('manifest', 'reference_sha256'),
                            ('lane_audit', 'sha256')]:
            self.assertEqual(record(name + '.json')[field], digest, name)
        self.assertTrue(all(record('verification.json')['checks'].values()))
        manifest = record('manifest.json')
        layers = record('lane_audit.json')['layers']
        self.assertEqual([row['events'] for row in layers], manifest['layer_events'])
        self.assertEqual(sum(manifest['layer_events']), record('delta.json')['front5_events'])
        self.assertTrue(all(row['exclusive'] for row in layers))

    def test_timelines(self):
        phases = (RESULTS / 'front5_timeline.html').read_text()
        rows = json.loads(re.search(r'<script id="phase-data"[^>]*>(.*?)</script>', phases).group(1))
        self.assertCountEqual([tuple(row[:3]) for row in rows],
                              [(c, l, p) for c in range(64) for l in range(5) for p in range(2)])
        manifest = record('manifest.json')
        self.assertIn(manifest['reference_sha256'], phases)
        hw = (RESULTS / 'resource_timeline.html').read_text()
        meta = json.loads(re.search(r'<script id="meta"[^>]*>(.*?)</script>', hw).group(1))
        self.assertEqual(manifest, {key: meta[key] for key in manifest})
        self.assertEqual(re.findall(r'<script id="blob-(\d+)"', hw), list('01234'))

    def test_local_links(self):
        pages = [ROOT / 'README.md', ROOT / 'ARCHITECTURE.md', ROOT / 'calibration/README.md',
                 *RESULTS.glob('*.md'), *RESULTS.glob('*.html')]
        for page in pages:
            text = page.read_text()
            pattern = r'\]\(([^)]+)\)' if page.suffix == '.md' else r'href="([^"]+)"'
            for href in re.findall(pattern, text):
                if href.startswith(('http://', 'https://')):
                    continue
                if href.startswith('#'):
                    self.assertIn('id="' + href[1:] + '"', text)
                else:
                    self.assertTrue((page.parent / href).exists(), (page.name, href))
