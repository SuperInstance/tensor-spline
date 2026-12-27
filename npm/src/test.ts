/**
 * Tests for the tensor-spline JavaScript/TypeScript port.
 *
 * Run with: npm run build && npm test
 */

import { strict as assert } from 'node:assert';
import { test } from 'node:test';

import {
  EisensteinLattice,
  LowRankLinear,
  SplineLinear,
  compressionRatio,
  recommendVariant,
} from './index';

test('the lattice puts the origin first and stays inside the unit disk', () => {
  const lattice = new EisensteinLattice(7);
  assert.equal(lattice.positions.length, 7);
  assert.deepEqual(lattice.positions[0], [0, 0]);
  for (const [x, y] of lattice.positions) {
    assert.ok(Math.hypot(x, y) <= 1 + 1e-9);
  }
});

test('the lattice rejects an impossible size', () => {
  assert.throws(() => new EisensteinLattice(0));
});

test('nearestK returns the closest points first', () => {
  const lattice = new EisensteinLattice(7);
  const { distances, indices } = lattice.nearestK([0, 0], 3);
  assert.equal(distances.length, 3);
  assert.equal(indices.length, 3);
  for (let i = 1; i < distances.length; i++) {
    assert.ok(distances[i] >= distances[i - 1]);
  }
});

test('a spline layer has fewer parameters than a dense layer', () => {
  const layer = new SplineLinear(64, 64, 16);
  assert.equal(layer.numTrainableParams(), 16 + 64);
  assert.equal(layer.numEquivalentDenseParams(), 64 * 64 + 64);
  assert.ok(layer.compressionRatio() > 50);
});

test('the forward pass has the right shape', () => {
  const layer = new SplineLinear(8, 4, 4);
  const out = layer.forward([1, 0, 0, 0, 0, 0, 0, 0]);
  assert.equal(out.length, 4);
  const batch = layer.forward([
    [1, 0, 0, 0, 0, 0, 0, 0],
    [0, 1, 0, 0, 0, 0, 0, 0],
  ]);
  assert.equal(batch.length, 2);
  assert.equal(batch[0].length, 4);
});

test('the same weights give the same output', () => {
  const layer = new SplineLinear(8, 4, 4);
  const x = [1, 2, 3, 4, 5, 6, 7, 8];
  assert.deepEqual(layer.forward(x), layer.forward(x));
});

test('an unknown basis is rejected', () => {
  assert.throws(() => new SplineLinear(8, 4, 4, 'nonsense' as never));
});

test('a low-rank layer also compresses', () => {
  const layer = new LowRankLinear(64, 64, 8);
  assert.equal(layer.numLowRankParams(), 64 * 8 + 8 * 64 + 64);
  assert.equal(layer.numEquivalentDenseParams(), 64 * 64 + 64);
  assert.ok(layer.compressionRatio() > 1);
  assert.equal(layer.forward([1, 2, 3, 4, 5, 6, 7, 8]).length, 64);
});

test('the compression report counts the parameters', () => {
  const report = compressionRatio(16, 16, 4);
  assert.equal(report.originalParams, 16 * 16 + 16);
  assert.equal(report.splineParams, 4 + 16);
  assert.ok(report.ratio > 1);
});

test('the task-aware recommendation picks a variant', () => {
  assert.equal(recommendVariant('smooth drift regression'), 'spline');
  assert.equal(recommendVariant('image classification'), 'lowrank');
});