import { test } from 'node:test'
import assert from 'node:assert/strict'
import { PerspectiveCamera, Vector3 } from 'three/webgpu'
import { scenes } from '../tools/load-showcase.mjs'

const { FrameBudget, FrameQueue, visibleFrames, makeCourt, Space, LightBalls, ballRadius,
  fitView, openingView, seedCourt, dropTrio, ballColors } = await scenes({source:true})

test('hidden views cancel work, reset the clock and never schedule duplicate frames', () => {
  const page = new EventTarget()
  const change = hidden => {
    page.hidden = hidden
    page.dispatchEvent(new Event('visibilitychange'))
  }
  let calls = 0, reset = 0
  const frames = new Set()
  const clock = {
    requestAnimationFrame(fn) { frames.add(fn); return fn },
    cancelAnimationFrame(fn) { assert(frames.delete(fn)) },
  }
  page.hidden = true
  const stop = visibleFrames(() => ++calls < 2, () => reset++, clock, page)
  assert.equal(frames.size,0)
  change(false)
  change(true)
  assert.equal(frames.size,0)
  change(false)
  for (let t=0; t<2; t++) {
    assert.equal(frames.size,1)
    const [cb] = frames
    frames.clear()
    cb(t*16)
  }
  assert.equal(frames.size,0)
  stop()
  change(true)
  change(false)
  assert.equal(calls,2)
  assert.equal(reset,3)
  assert.equal(frames.size,0)
})

test('frames in flight are bounded and a failed GPU submission frees a slot', async () => {
  const queue = new FrameQueue(2)
  assert.throws(() => new FrameQueue(0))
  let finish
  const errors = []
  const fail = e => errors.push(e.message)
  queue.track(new Promise(done => { finish = done }), fail)
  queue.track(Promise.reject(new Error('device gone')), fail)
  assert(queue.full)
  await Promise.resolve()
  assert(!queue.full)
  assert.deepEqual(errors,['device gone'])
  finish()
  await Promise.resolve()
  queue.track(Promise.resolve(), fail)
  assert(!queue.full)
})

test('a slow moving view reduces work, a stop and a clock reset immediately restore it', () => {
  const budget = new FrameBudget()
  let pressure
  for (let t=0; t<3000; t+=32) pressure = budget.tick(t,true,true)
  assert(pressure > 0 && pressure <= 1)
  assert.equal(budget.percentiles().p95,32)
  assert.equal(budget.percentiles().fps,31.25)
  assert.equal(budget.tick(3010,false,true),0)
  assert.equal(budget.tick(3000,true,true),0)
  assert.equal(budget.percentiles(),null)
  for (let t=0; t<3000; t+=32) assert.equal(budget.tick(t,true,false),0)
})

for (const [width,height] of [[1920,1080],[390,844],[1024,768],[2560,1080]]) {
  test('court physics, reset and projection at '+width+' × '+height, () => {
    const world = makeCourt()
    const space = new Space(world)
    const balls = new LightBalls(space)
    const camera = new PerspectiveCamera(40,width/height,.035,100)
    const target = new Vector3()
    try {
      fitView(camera,width/height)
      openingView(camera,target)
      camera.updateMatrixWorld()
      let reference
      for (const hz of [30,60,90,120,144]) {
        seedCourt(balls,camera,target)
        assert.equal(balls.count,3)
        for (const {lamp} of balls.balls) {
          const ndc = lamp.position.clone().project(camera)
          assert(Math.max(Math.abs(ndc.x),Math.abs(ndc.y),Math.abs(ndc.z))<1, 'Emitter outside frame')
          assert.equal(lamp.userData.radius,ballRadius)
          assert.equal(lamp.parent,world.scene)
        }
        for (let frame=0; frame<hz*2; frame++) {
          balls.advance(1/hz)
          for (const {lamp,position,previous} of balls.balls) {
            assert(lamp.position.distanceTo(position) <= previous.distanceTo(position)+1e-6)
            assert(position.y>=ballRadius-.01)
          }
        }
        assert.equal(balls.count,3)
        const positions = balls.balls.map(b => b.lamp.position.clone())
        reference ??= positions
        positions.forEach((p,i) => assert(p.distanceTo(reference[i])<1e-5,'Frame-rate dependent physics at '+hz))
        balls.paused = true
        assert.equal(balls.advance(.25),false)
        balls.balls.forEach((b,i) => assert(b.lamp.position.equals(positions[i])))
      }
      for (let tint=0; tint<ballColors.length; tint++) {
        dropTrio(balls,camera,target,tint)
        assert.equal(balls.count,3)
        assert.equal(balls.balls[0].lamp.color.getHex(),ballColors[tint].color)
        assert.equal(world.scene.children.filter(child => child.isPointLight).length,3)
      }
      balls.clear()
      assert.equal(balls.count,0)
      assert.equal(world.scene.children.filter(child => child.isPointLight).length,0)
    } finally {
      balls.dispose()
      space.dispose()
      world.dispose()
    }
  })
}
