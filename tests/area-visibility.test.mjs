import { test } from 'node:test'
import assert from 'node:assert/strict'
import { packAreaSources } from '../src/experiments/areaVisibility.ts'

test('one panel guides all three tint channels and clears its data when removed', () => {
  const out = new Float32Array(12)
  const lights = new Float32Array([1, 2, 3, -1, 0, 0, 0, 0])
  const axes = new Float32Array([.75, 0, 0, 0, 0, 0, .25, 0])
  assert.equal(packAreaSources(out, lights, axes, 1, false), 7)
  assert.deepEqual([...out], [1,2,3,.25, 1,2,3,.25, 1,2,3,.25])
  assert.equal(packAreaSources(out, lights, axes, 0, false), 0)
  assert.deepEqual(out, new Float32Array(12))
})

test('the third panel gets a guide only when its channel is independent', () => {
  const out = new Float32Array(12)
  const lights = new Float32Array(32), axes = new Float32Array(32)
  lights.set([4, 5, 6, -1], 16)
  axes.set([0, 0, .5, 0, 0, 1, 0, 0], 16)
  assert.equal(packAreaSources(out, lights, axes, 3, false), 4)
  assert.deepEqual([...out.subarray(8)], [4, 5, 6, .5])
  assert.equal(packAreaSources(out, lights, axes, 4, false), 0)
  assert.deepEqual(out, new Float32Array(12))
  assert.equal(packAreaSources(out, lights, axes, 4, true), 4)
  axes[21] = 0
  assert.equal(packAreaSources(out, lights, axes, 3, false), 0)
  assert.deepEqual(out, new Float32Array(12))
})
