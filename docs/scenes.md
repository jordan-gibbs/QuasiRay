# What the scenes taught us

These scenes isolate problems that were easy to miss with a stationary camera. Each section gives a change you can try in your own project. Links to localhost assume `npm run dev` on the default port.

These images are frames from QuasiRay’s WebGPU renderer. For the rangefinder and bronze studies, we used a dark backdrop and warm and cool lights to make the material response easier to see. The lab links open the original lighting setups.

## The kitchen · Break up the highlight before adding more detail

[Orbit the kitchen](https://quasiray.pages.dev/kitchen) · [Lighting and placement](../src/scenes/kitchenOrbitScene.ts) · [Fruit finish](../src/scenes/fruitFinish.ts)

Drag to orbit, hold Shift and drag to pan, and scroll to zoom. Double-click or press Home to reset the view.

The apple had detailed color and pore normals, but its roughness varied very little. A uniform highlight made it look plastic. The finish pass separates pale flecks and broader pigment changes from the registered color map, then bakes a small variation into roughness once. The original normal map still describes the pores. The apple uses stronger wax variation than the lime.

Try moving a broad rectangular light across a stationary object. If the highlight stays uniform while the color changes, inspect the green channel of the packed roughness texture. Keep that map in the same UV space as the color map. A sharper normal map alone can add sparkle without fixing the shape of the highlight.

The kitchen also gives a useful starting point for scale. It uses an HDR panorama rotated by a quarter turn, one rectangular key light and 4096 surface samples. The camera lens radius is 0.0023 in this scene's units. If you import a model at a different scale, adjust the radius, near plane and focus distance together.

## Rangefinder · Separate a solid lens from a thin pane

[Open the camera](http://localhost:5173/?mode=lab&scene=leica-hero) · [Glass preparation](../src/scenes/leicaHeroScene.ts) · [Dielectric trace](../src/experiments/shaders/traceDielectric.wgsl)

![Rangefinder lens and viewfinder](gallery/02-rangefinder.webp)

The objective and the flat viewfinder windows shared material information. Their light paths are different. The loader separates closed components from open sheets. The polished solid uses a dedicated path to reduce speckle. The windows use zero thickness and infinite attenuation distance.

```ts
const lens = new THREE.MeshPhysicalMaterial({
  transmission: 1, ior: 1.52, roughness: 0.02, metalness: 0, thickness: 0.04,
});
lens.userData.opticalGlass = true;
const pane = lens.clone();
pane.thickness = 0;
pane.attenuationDistance = Infinity;
delete pane.userData.opticalGlass;
```

Reserve `opticalGlass` for a solid polished optic. Inspect the mesh boundaries if glass looks black or the viewfinder distorts the background. Rebuild the scene after changing the classification.

## Wine bottles · Preserve the label and color the liquid over distance

[Open the loft](http://localhost:5173/?mode=lab&scene=sunlit-loft&preset=5) · [Bottle materials](../src/scenes/sunlitLoftScene.ts) · [Model and textures](../public/assets/sunlit_loft/wine_bottles_01)

![Two bottles with translucent glass and cutout labels](gallery/03-bottles-in-the-loft.webp)

The labels showed black rectangles when the transparent border was lost. Two label images now carry alpha in PNGs. Follow the glTF image references when converting textures. A JPEG with the same base name can discard that information.

Separate the glass shell from the liquid. The loft uses index of refraction 1.52 for glass and 1.34 for wine. The wine color goes into `attenuationColor` with a finite `attenuationDistance`. A white base color avoids tinting the ray again at every boundary. Compare the thin edge to the middle of a bottle against a bright background.

## Glass dragon · Follow the checkered cloth through the glass

[![Amber glass dragon and a checkered backdrop](gallery/06-glass-dragon.webp)](gallery/06-glass-dragon.webp)

Follow a check across the dragon’s back to see how refraction bends the pattern. The thin horns stay pale gold while the thicker body turns deep amber. That shift comes from the distance light travels through the glass.

This frame came from the real-time renderer using the [Dragon Attenuation sample](https://github.com/KhronosGroup/glTF-Sample-Assets/tree/main/Models/DragonAttenuation). See the [model credits and terms](../THIRD_PARTY.md#glass-dragon).

## Loft · Check the window before raising the light level

[Open the room](http://localhost:5173/?mode=lab&scene=sunlit-loft) · [Scene setup](../src/scenes/sunlitLoftScene.ts)

![Sunlight and window shadows in the loft](gallery/01-lounge.webp)

The room has a known opening on the negative X wall. For this specific layout the renderer can reject some exterior light rays that cannot pass through the window. Only pass an `interiorAperture` for a room that meets those assumptions. Omit it for an open model or a room with other openings.

If indirect light disappears, temporarily remove the aperture hint, disable auto-exposure and compare the window edges. Also check for an emissive bulb paired with a light at the same position. The loft uses `material.userData.skipEmissiveNEE` on selected emitters to avoid counting that light twice.

## Studio · Use a neutral background to inspect the material

| [White studio](http://localhost:5173/?mode=lab&scene=photoscanned-studio) | [Bronze lion](http://localhost:5173/?mode=lab&scene=lion-studio) |
| --- | --- |
| ![White studio sculptures](gallery/04-white-studio.webp) | ![Grazing highlights on the bronze lion](gallery/05-bronze-detail.webp) |

In the [studio loader](../src/scenes/photoscannedStudioScene.ts), a texture with roughness data might be a grayscale image or a packed occlusion, roughness and metalness map. Interpreting the red channel as occlusion on a grayscale map can create dark patches. Inspect the file and its glTF bindings first.

Orbit the [lion](../src/scenes/lionStudioScene.ts) until light grazes the mane. Compare the silhouette and the moving highlights separately. Check tangents, normal orientation and roughness before increasing surface sample counts. The sample count mainly affects lighting reuse. It cannot repair missing geometric detail.
