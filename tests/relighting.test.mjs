import { test } from 'node:test'
import assert from 'node:assert/strict'
import { PerspectiveCamera, Ray, Vector3 } from 'three/webgpu'
import { scenes } from '../tools/load-showcase.mjs'

const { FrameBudget, FrameQueue, visibleFrames, makeCourt, lightCourt, courtLooks, Space, LightBalls, ballRadius,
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

test('switching the sun preserves all geometry and updates direction, brightness and tint', () => {
  const world = makeCourt()
  try {
    const {sun,scene} = world
    const dusk = sun.position.clone()
    const tint = sun.color.clone()
    const children = [...scene.children]
    const {angle,elevation,power} = courtLooks.daylight
    lightCourt(world,'daylight',angle,elevation,power)
    assert(sun.position.distanceTo(dusk)>1)
    assert(!sun.color.equals(tint))
    assert.equal(sun.intensity,4.3)
    assert(courtLooks.daylight.exposure>courtLooks.dusk.exposure)
    lightCourt(world,'dusk',-90,30,0,0x5affbc)
    assert.equal(sun.intensity,0)
    assert(Math.abs(sun.position.y-10)<1e-5)
    assert(sun.position.x<0)
    assert.equal(sun.color.getHex(),0x5affbc)
    const d = courtLooks.dusk
    lightCourt(world,'dusk',d.angle,d.elevation,d.power)
    assert(sun.position.equals(dusk) && sun.color.equals(tint))
    assert.equal(sun.intensity,4.3*13/100)
    assert.deepEqual(scene.children,children)
  } finally { world.dispose() }
})

test('dragging a visible paused lamp synchronizes physics and cannot cross a floor', () => {
  const world = makeCourt(), space = new Space(world), balls = new LightBalls(space)
  try {
    const camera = new PerspectiveCamera(), target = new Vector3()
    fitView(camera,16/9)
    openingView(camera,target)
    seedCourt(balls,camera,target)
    balls.paused = true
    const first = balls.balls[0]
    const above = first.lamp.position.clone().add(new Vector3(0,.6,0))
    const ray = new Ray(above,new Vector3(0,-1,0))
    assert.equal(balls.pick(ray),first)
    assert(balls.reposition(first,above))
    assert(first.lamp.position.distanceTo(above)<1e-6)
    assert.equal(first.velocity.length(),0)
    assert(balls.reposition(first,above.clone().setY(-5)))
    assert(first.position.y>=ballRadius-.001 && first.position.y<above.y)
    assert(first.previous.equals(first.position))
    assert(first.lamp.position.equals(first.position))
    assert.equal(balls.advance(1/30),false)
    balls.clear()
    assert.equal(balls.pick(ray),undefined)
    assert.equal(balls.reposition(first,above),false)
  } finally { balls.dispose(); space.dispose(); world.dispose() }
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

test('clear emitters skip redundant checks until a push or a new physics step',()=>{
  const world=makeCourt(),space=new Space(world),balls=new LightBalls(space)
  try{
    const camera=new PerspectiveCamera(),target=new Vector3()
    fitView(camera,16/9)
    openingView(camera,target)
    seedCourt(balls,camera,target)
    const [a,b,c]=balls.balls
    for(const [i,ball] of balls.balls.entries()){
      ball.position.set(i,2,0)
      ball.velocity.setScalar(0)
    }
    const queries=[]
    space.sphereContact=(p,r,n)=>{
      queries.push(p)
      // The first wall contact forces b into a after the pair check.
      if(p===b.position && p.x>.39 && p.x<.41){n.set(-1,0,0);return .1}
      return 0
    }
    balls.advance(1/180)
    assert.deepEqual(queries,[a.position,b.position,c.position])
    queries.length=0
    b.position.x=.4
    balls.advance(1/180)
    assert(a.position.x<0)
    assert(queries.filter(p=>p===a.position).length>=2)
    assert.equal(queries.filter(p=>p===c.position).length,1)
  }finally{balls.dispose();space.dispose();world.dispose()}
})
