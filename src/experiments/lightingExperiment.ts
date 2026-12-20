// Local Playground experiments are selected once, before pipeline creation.
// The shader compiler can discard the inactive paths. Sampling phase never
// advances the reprojection clock, checkerboard or the camera jitter.
// Share the moving disk estimator and its release path in the split-grid
// tests. The two ablations only affect composition in the diagnostic CLI.
const pacedTrials = ['tempo','tempoTight'] as const
export const usesPacedRefresh = (variant?:LightingVariant) => pacedTrials.some(key=>key===variant)
const obliqueTrials=['prismAniso','prismSharp'] as const
const paceTrials=['prismPath','prismClip','prismTight','prismSwift','prismLuster','prismFilament','prismFuse','prismCalm','prismWeave'] as const
export const parallelSource=(v?:LightingVariant)=>v==='prismFan'||paceTrials.some(k=>k===v)
export const usesAreaGuide=(v?:LightingVariant)=>v==='prismCalm'||v==='prismWeave'
export const usesFusedTraversal=(v?:LightingVariant)=>v==='prismFuse'||usesAreaGuide(v)
export const usesFilament=(v?:LightingVariant)=>v==='prismFilament'||usesFusedTraversal(v)
export const usesHull=(v?:LightingVariant)=>v==='prismClip'||v==='prismTight'||v==='prismSwift'||v==='prismLuster'||usesFilament(v)
const flightTrials=['prismPorts','prismAim','prismQuad','prismFan',...paceTrials] as const
const flight=(v?:LightingVariant)=>flightTrials.some(k=>k===v)
export const usesFastGather=flight
export const usesQuadLights=(v?:LightingVariant)=>v==='prismQuad'||parallelSource(v)
const instanceTrials=['prismMask','prismQueue','prismPack','prismOrder','prismFront','prismLead','prismHit','prismQuick','prismMemo','prismBank','prismTile','prismCycle','prismStore',...flightTrials] as const
export const usesInstanceMask=(v?:LightingVariant)=>instanceTrials.some(k=>k===v)
export const usesVisitPacket=(v?:LightingVariant)=>usesInstanceMask(v) && v!=='prismOrder' && v!=='prismQueue' && v!=='prismMask'
export const usesFieldReuse=(v?:LightingVariant)=>v==='prismMemo'||v==='prismBank'||v==='prismCycle'||v==='prismStore'||flight(v)
export const usesSolarCache=(v?:LightingVariant)=>v==='prismTile'||v==='prismCycle'||v==='prismStore'||flight(v)
const surfaceTrials=['prismRest','prismDiskEdge','prismLink','prismRay','prismThread','prismSeatEdge','prismHold','prismAnchor','prismArray','prismTrack','prismDepth','prismSpan',...instanceTrials] as const
export const usesLightSlots=(v?:LightingVariant)=>v==='prismArray'||v==='prismDepth'||v==='prismSpan'||usesInstanceMask(v)
export const usesSurfaceTiming=(v?:LightingVariant)=>surfaceTrials.some(key=>key===v)
export const usesOpticalShadow=(v?:LightingVariant)=>usesSurfaceTiming(v) && v!=='prismRest'
export const usesOpticalSweep=(v?:LightingVariant)=>usesSurfaceTiming(v) && v!=='prismDiskEdge'
const continuityTrials=['prismRelay','prismPatch','prismLocal','prismLamp','prismWalk','prismGame','prismStride','prismRun',...surfaceTrials] as const
const detailMotionTrials=[...continuityTrials,'prismDetail','prismSharp'] as const
export const usesCurrentDetail=(variant?:LightingVariant)=>detailMotionTrials.some(k=>k===variant)
const speedTrials=[...continuityTrials,...obliqueTrials,'prismDetail','prismShade','prismDuet','prismJoint'] as const
const motionTrials=[...speedTrials,'prismMotion','prismEdge','prismPulse','prismSky','prismSeat','prismBridge','prismFlow','prismTaps'] as const
export const usesLocalMotion=(variant?:LightingVariant)=>motionTrials.some(k=>k===variant)
const finePhaseTrials=[...motionTrials,'prismClear','prismRadius','prismGlow','prismAA','prismEmitter'] as const
const singleBounceTrials=[...finePhaseTrials,'prismLean','prismLive','prismGrid','prismAlt','prismFlux'] as const
export const usesOpticalPass=(variant?:LightingVariant)=>singleBounceTrials.some(k=>k===variant)
const detailTrials=[...singleBounceTrials,'prism','prismField','prismDisk','prismPair','prismFast'] as const
export const usesMirrorDetail=(variant?:LightingVariant)=>detailTrials.some(k=>k===variant)
const reflectionTrials = [...detailTrials,'specNow','specField','specLattice','glaze','glazePhase','glazeField'] as const
export const usesReflectedField=(variant?:LightingVariant)=>['specField','specLattice','glazeField','prismField','prismDisk','prismLive','prismFlux','prismGlow','prismEmitter'].some(k=>k===variant)
const coneTrials = ['arc','arcHalf',...reflectionTrials] as const
export const usesCone=(variant?:LightingVariant)=>coneTrials.some(key=>key===variant)
const reconstructionTrials = ['weave','fiber',...coneTrials] as const
export const usesReconstruction=(variant?:LightingVariant)=>reconstructionTrials.some(key=>key===variant)
const velocityTrials = ['velocity',...reconstructionTrials] as const
export const usesLayerCoverage = (variant?:LightingVariant) => velocityTrials.some(key=>key===variant)
export const usesReceiverRate = (variant?:LightingVariant) => velocityTrials.some(key=>key===variant)
const windowTrials = ['window','window4',...velocityTrials] as const
export const usesWindowVisibility = (variant?:LightingVariant) => windowTrials.some(key=>key===variant)
const economyTrials = ['lean',...windowTrials] as const
export const usesResolveEconomy = (variant?:LightingVariant) => economyTrials.some(key=>key===variant)
const directTrials = ['waves',...economyTrials] as const
export const usesVisibilityPass = (variant?:LightingVariant) => directTrials.some(key=>key===variant)
const transportTrials = ['transport','transportWide','transportFast',...directTrials] as const
const fluxTrials = ['flux','fluxWide',...transportTrials] as const
const driftTrials = ['drift','driftHalf','driftWide',...fluxTrials] as const
const carryTrials = ['carryField','carryWide','carryHybrid',...driftTrials] as const
const responseTrials = ['signal','signalWide','pulse','pulseSoft','pulseWide',...carryTrials] as const
export const usesFieldChange = (variant?:LightingVariant) => responseTrials.some(key=>key===variant)
const streamTrials = ['stream','streamWide','streamCenter',...responseTrials] as const
const packedTrials = ['coherent','coherentBox',...streamTrials] as const
export const usesPackedCaster = (variant?:LightingVariant) => packedTrials.some(key=>key===variant)
const depthTrials = ['facet','facetT','solid','solidT','motion','motionBox','motionFast',...pacedTrials,...packedTrials] as const
export const usesDepthCoverage = (variant?:LightingVariant) => depthTrials.some(key=>key===variant)
const nativeSunTrials = ['stride','pace','pace8','rigid','bend','arcFit','glide','glideId',...depthTrials] as const
export const usesNativeSun = (variant?:LightingVariant) => nativeSunTrials.some(key=>key===variant)
const rasterTrials = ['kinetic',...nativeSunTrials] as const
export const usesRasterSlots = (variant?:LightingVariant) => rasterTrials.some(key=>key===variant)
const sweptTrials = ['swept','flow',...rasterTrials] as const
export const usesCasterMask = (variant?:LightingVariant) => sweptTrials.some(key=>key===variant)
const contactTrials = ['contact','propFresh',...sweptTrials] as const
export const usesContactRays = (variant?:LightingVariant) => contactTrials.some(key=>key===variant)
export function casterSource(variant:LightingVariant|undefined, shadow:string, mask:string){
  const source=usesCasterMask(variant)&&!usesPackedCaster(variant)?shadow+'\n'+mask+'\n':
    'fn casterMask(p:vec3f) -> u32 { return 0u; }\nfn casterAt(p:vec3f,i:u32) -> bool { return false; }\n'
  return source+'fn receiverMask(p:vec4f)->u32 { return '+
    (usesPackedCaster(variant)?'u32(max(0.0,p.w-1.0))':'casterMask(p.xyz)')+'; }\n'
}
const splitTrials = ['continuity','minusIS','minusID','lobe','support','nearby','surface','active',
  'edgeLock','response','polish','reach','centered','tracking','vector','runner','pivot',
  'cosineControl','directional','cosineMobile','directionalMobile','dirGuard','sampleMask','subpixel',
  'playControl','playField','playStandard','fieldFocus','sky16','play',...contactTrials] as const
export const lightingVariants = [
  'baseline', 'noSeed', 'field', 'noWide', 'highShadow', 'noGloss',
  'noBounce', 'diffuse', 'shadows', 'direct', 'noReuse',
  'control', 'candidate', 'combined',
  'responsive', 'reservoir', 'resolve', 'track', 'dimVis',
  'mobile', 'game', 'live',
  'lattice', 'hemi', 'sparse', 'soft', 'pair', 'quad', 'relay', 'delta',
  'steady','separate','adaptive','local','retain','sweep',
  'coverage','wide','octet','diskMap','mapped','smooth','contour','clarity','crisp',...splitTrials,
] as const
export type LightingVariant = typeof lightingVariants[number]
export interface LightingExperiment {
  variant?: LightingVariant
  // Opt-in scratch readback for opaque lab fixtures only. No extra bindings.
  shadowProbe?: boolean
  seed?: number
  rotation?: number
  // Live composition control for opaque surfaces in the lighting lab.
  inspection?: {directOnly:boolean}
  // Optional local diagnostic. Do not allocate or print anything in regular runs.
  onLightFrame?: (description:string)=>void
}

export function lightingFeatures(variant: LightingVariant='baseline') {
  const recover=splitTrials.some(key=>key===variant)
  const disk=recover||['soft','pair','quad','relay','delta','steady','separate','adaptive','local','retain','sweep',
    'coverage','wide','octet','diskMap','mapped','smooth','contour','clarity','crisp'].includes(variant)
  const mobile=usesContactRays(variant)||['game','mobile','relay','delta','active','cosineMobile','directionalMobile','dirGuard',
    'playControl','playField','playStandard','fieldFocus','play'].includes(variant)
  const follow=disk||['responsive','track','game','live','lattice','hemi','sparse'].includes(variant)
  const nativeResolve=variant==='vector'||variant==='runner'||variant==='pivot'
  return {disk,mobile,follow,recover,nativeResolve,visibility:disk||['dimVis','game','live'].includes(variant),
    resolve:variant==='resolve'||(follow && variant!=='track')}
}

// Keep storage allocation and shader specialization in lockstep. Play uses
// the user's gains and sampling schedule, even on a scene with a smooth sky.
export function fieldFeatures(variant: LightingVariant='baseline'){
  const diagnostic=['cosineControl','cosineMobile','directional','directionalMobile','dirGuard'].includes(variant)
  const guard=usesContactRays(variant)||['dirGuard','playField','fieldFocus','play'].includes(variant)
  const table=guard||variant==='directional'||variant==='directionalMobile'
  const cosine=table||diagnostic||variant==='playControl'
  const sky=usesContactRays(variant)||['sampleMask','subpixel','sky16','play'].includes(variant)
  return {diagnostic,guard,table,cosine,sky}
}

export function lightingConstants(options: LightingExperiment = {}) {
  const {variant='baseline', seed=0, rotation=0} = options
  if (!lightingVariants.includes(variant)) throw Error('Unknown lighting experiment '+variant)
  for (const n of [seed,rotation]) {
    if (!Number.isSafeInteger(n) || n < 0 || n > 0xffffffff) throw Error('Invalid sampling seed')
  }
  const {disk,mobile,follow,visibility,recover}=lightingFeatures(variant)
  const {guard,table,cosine}=fieldFeatures(variant)
  return [
    'const qr_shadowProbe = '+(options.shadowProbe===true)+';',
    'const qrScreenSeed = '+seed+'u;',
    'const qrGraphSeed = '+rotation+'u;',
    ...lightingVariants.map(key=>'const qr_'+key+' = '+(key===variant)+';'),
    'const qr_disk = '+disk+';',
    'const qr_rasterSlots = '+usesRasterSlots(variant)+';',
    'const qr_paced = '+usesPacedRefresh(variant)+';',
    'const qr_packed = '+usesPackedCaster(variant)+';',
    'const qr_streaming = '+streamTrials.some(key=>key===variant)+';',
    'const qr_responseField = '+usesFieldChange(variant)+';',
    'const qr_fieldCarry = '+carryTrials.some(key=>key===variant)+';',
    'const qr_driftCorrection = '+driftTrials.some(key=>key===variant)+';',
    'const qr_fluxTrial = '+fluxTrials.some(key=>key===variant)+';',
    'const qr_transportTrial = '+transportTrials.some(key=>key===variant)+';',
    'const qr_visibilityPass = '+usesVisibilityPass(variant)+';',
    'const qr_resolveEconomy = '+usesResolveEconomy(variant)+';',
    'const qr_velocityPath = '+usesLayerCoverage(variant)+';',
    'const qr_arcPath = '+usesCone(variant)+';',
    'const qr_reflectionPath = '+reflectionTrials.some(k=>k===variant)+';',
    'const qr_liveReflection = '+usesReflectedField(variant)+';',
    'const qr_finePhase = '+finePhaseTrials.some(k=>k===variant)+';',
    'const qr_finiteLight = qr_prismDisk || qr_prismLive || qr_prismFlux || qr_prismGlow || qr_prismEmitter;',
    'const qr_motionPath = '+usesLocalMotion(variant)+';',
    'const qr_traceBudget = '+speedTrials.some(k=>k===variant)+';',
    'const qr_missingSupport = '+continuityTrials.some(k=>k===variant)+';',
    'const qr_pairPoint = '+(usesOpticalShadow(variant) && variant!=='prismLink' && variant!=='prismDiskEdge')+';',
    'const qr_pointVisibility = '+usesOpticalShadow(variant)+';',
    'const qr_pairMask = qr_prismGame || qr_prismStride || qr_prismRun || '+usesSurfaceTiming(variant)+';',
    'const qr_checkGloss = qr_pairMask || qr_prismLamp || qr_prismPatch || qr_prismWalk;',
    'const qr_shareGloss = qr_traceBudget && !qr_prismShade;',
    'const qr_worldSky = qr_traceBudget && !qr_prismDuet;',
    'const qr_missingRay = qr_traceBudget || qr_prismSeat || qr_prismBridge || qr_prismTaps;',
    'const qr_lampResponse = qr_traceBudget || qr_prismBridge || qr_prismFlow || qr_prismTaps;',
    'const qr_radiusFilter = qr_prismRadius || qr_prismAA || qr_prismEmitter || qr_motionPath;',
    'const qr_opticalPass = '+usesOpticalPass(variant)+';',
    'const qr_mirrorDetail = '+usesMirrorDetail(variant)+';',
    'const qr_freshLobe = qr_mirrorDetail || qr_glaze || qr_glazePhase || qr_glazeField;',
    'const qr_phase = qr_mirrorDetail || qr_glazePhase || qr_specLattice || qr_glazeField;',
    'const qr_instMask = '+(usesInstanceMask(variant)&&variant!=='prismOrder')+';',
    'const qr_visitPacket = '+usesVisitPacket(variant)+';',
    'const qr_parallelSource = '+parallelSource(variant)+';',
    'const qr_longSun = qr_prismAim || qr_prismQuad || qr_parallelSource;',
    'const qr_hull = '+usesHull(variant)+';',
    'const qr_areaGuide = '+usesAreaGuide(variant)+';',
    'const qr_fused = '+usesFusedTraversal(variant)+';',
    'const qr_filament = '+usesFilament(variant)+';',
    'const qr_guidedSky = qr_prismLuster || qr_filament;',
    'const qr_fastPath = qr_prismPath || qr_prismTight || qr_prismSwift || qr_guidedSky;',
    'const qr_sharedRays = qr_prismSwift || qr_guidedSky;',
    'const qr_fastGather = '+usesFastGather(variant)+';',
    'const qr_deferVisits = qr_prismQuick || qr_prismMemo || qr_prismBank || qr_prismCycle || qr_prismStore || qr_prismTile || '+flight(variant)+';',
    'const qr_frontRay = qr_prismFront || qr_prismHit || qr_deferVisits;',
    'const qr_earlyShadow = qr_deferVisits;',
    'const qr_frontCone = qr_prismOrder || qr_prismFront || qr_prismLead;',
    'const qr_coneMask = qr_prismPack || qr_prismMask || qr_prismFront || qr_prismWeave;',
    'const qr_fieldReuse = '+usesFieldReuse(variant)+';',
    'const qr_fieldIntegral = qr_prismBank || qr_prismStore;',
    'const qr_receiverPair = '+(variant==='prismSpan')+';',
    'const qr_halfDisk = qr_arcHalf || qr_reflectionPath;',
    'const qr_receiverRate = '+usesReceiverRate(variant)+';',
    'const qr_slabCast = qr_motionBox || qr_motionFast || qr_coherentBox || qr_paced || qr_streaming;',
    'const qr_contourFilter = qr_flow || qr_rasterSlots;',
    'const qr_followSurface = qr_glide || qr_glideId;',
    'const qr_keepId = qr_rigid || qr_arcFit || qr_glideId;',
    'const qr_curved = qr_bend || qr_arcFit || qr_followSurface || '+usesDepthCoverage(variant)+';',
    'const qr_footprint = qr_pace || qr_pace8 || qr_keepId || qr_curved;',
    'const qr_recover = '+recover+';',
    'const qr_guardContact = '+guard+';',
    'const qr_dirTable = '+table+';',
    'const qr_cosineTrial = '+cosine+';',
    'const qr_trackDetail = qr_tracking || qr_runner || qr_pivot || qr_cosineTrial || qr_sampleMask || qr_subpixel || qr_sky16 || qr_playStandard;',
    'const qr_shape = qr_polish || qr_response || qr_trackDetail;',
    'const qr_recenter = qr_centered || qr_trackDetail;',
    'const qr_edges = qr_shape || qr_edgeLock;',
    'const qr_sharpVis = qr_crisp || qr_recover;',
    'const qr_stableVis = qr_clarity || qr_sharpVis;',
    'const qr_wideDisk = qr_smooth || qr_contour || qr_stableVis;',
    'const qr_penumbra = qr_coverage || qr_wide || qr_mapped || qr_wideDisk;',
    'const qr_mapDisk = qr_diskMap || qr_mapped || qr_wideDisk;',
    'const qr_continuous = qr_sweep || qr_penumbra || qr_octet || qr_mapDisk;',
    'const qr_follow = '+follow+';',
    'const qr_mobileField = '+mobile+';',
    'const qr_visibility = '+visibility+';',
    ''
  ].join('\n')
}

// Both passes use this mask. The blue visibility channel can aggregate
// several lights, so it cannot be treated as a two-sample observation then.
export function changedDisks(lights:Float32Array,count:number,unchanged:number){
  let bits=0
  for(let i=0;i<Math.min(count,count>3?2:3);i++){
    const o=8*i
    if((unchanged&(1<<i)) || lights[o+3]<-0.5 || lights[o+3]>=0.5 || lights[o+7]<=0)continue
    if(lights[o+4]>0 || lights[o+5]>0 || lights[o+6]>0)bits|=1<<i
  }
  return bits
}
