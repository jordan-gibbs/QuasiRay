// Use the real demo setup through Vite so deployment URL rewriting and
// module deduplication match the browser examples.
export { World, makeCourt, lightCourt, courtLooks, duskExposure, skyMap } from '../examples/relighting/world';
export { Space } from '../examples/relighting/space';
export { FrameBudget } from '../examples/relighting/frameBudget';
export { FrameQueue, visibleFrames } from '../examples/relighting/visibleFrames';
export { LightBalls, ballRadius, ballColors } from '../examples/relighting/lightBalls';
export { fitView, openingView, seedCourt, dropTrio } from '../examples/relighting/court/motion';
export { fitStudio, openStudio, dropStudio } from '../examples/relighting/studio/motion';
export { setupStudio, studioFill, lightStudio } from '../examples/relighting/studio/scene';
