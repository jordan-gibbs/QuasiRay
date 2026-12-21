# Third-party notices

The [MIT license](LICENSE) covers the original QuasiRay code and documentation. Third-party code and scene assets retain their own terms. The browser builds include `LICENSE.txt` and `THIRD_PARTY.txt`.

## Software

| Component | Use | License |
| --- | --- | --- |
| [Three.js](https://github.com/mrdoob/three.js) | WebGPU rendering, TSL, loaders and controls | [MIT](third-party/three.LICENSE) |
| [three-gpu-pathtracer](https://github.com/gkjohnson/three-gpu-pathtracer) | Reference renderer and the reflection normal correction adapted in `labPipelines.ts` | [MIT](third-party/three-gpu-pathtracer.LICENSE) |
| [three-mesh-bvh](https://github.com/gkjohnson/three-mesh-bvh) | Reference renderer dependency | [MIT](third-party/three-mesh-bvh.LICENSE) |
| [@pmndrs/upscaler](https://github.com/pmndrs/upscaler) | Temporal reconstruction, including AMD FidelityFX work | [MIT and AMD notices](third-party/pmndrs-upscaler.LICENSE) |

The interactive viewer and kitchen use a self-hosted Latin subset of [Google Sans](https://fonts.google.com/specimen/Google+Sans) under the [SIL Open Font License 1.1](src/fonts/OFL.txt).

The SDK keeps Three.js and the upscaler external. Its archive includes the notice for the adapted path tracer code. Build and native test tools are installed separately from their lockfiles. The experimental neural texture modules are disabled. No neural model weights are distributed.

## Scene assets

[Poly Haven](https://polyhaven.com/license) releases its models, textures and HDR environments under [CC0 1.0](https://creativecommons.org/publicdomain/zero/1.0/). The links below identify the source assets, including scans with locally adjusted textures, labels and materials.

| Scene or use | Source assets |
| --- | --- |
| Kitchen and still life | [Table](https://polyhaven.com/a/wooden_table_02), [cutting board](https://polyhaven.com/a/wooden_cutting_board), [apple](https://polyhaven.com/a/food_apple_01), [lime](https://polyhaven.com/a/food_lime_01), [pomegranate](https://polyhaven.com/a/food_pomegranate_01), [wooden bowl](https://polyhaven.com/a/wooden_bowl_01), [ceramic vase](https://polyhaven.com/a/ceramic_vase_02) |
| Studio and details | [Camera](https://polyhaven.com/a/Camera_01), [lion head](https://polyhaven.com/a/lion_head), [marble bust](https://polyhaven.com/a/marble_bust_01), [antique vase](https://polyhaven.com/a/antique_ceramic_vase_01), [brass vase](https://polyhaven.com/a/brass_vase_01) |
| Loft furniture | [Sofa](https://polyhaven.com/a/Sofa_01), [cabinet](https://polyhaven.com/a/modern_wooden_cabinet), [coffee table](https://polyhaven.com/a/modern_coffee_table_01), [lounge chair](https://polyhaven.com/a/mid_century_lounge_chair), [pillows](https://polyhaven.com/a/throw_pillows_01) |
| Loft props | [Plant](https://polyhaven.com/a/potted_plant_02), [books](https://polyhaven.com/a/book_encyclopedia_set_01), [frame](https://polyhaven.com/a/fancy_picture_frame_01), [desk lamp](https://polyhaven.com/a/desk_lamp_arm_01), [bottles](https://polyhaven.com/a/wine_bottles_01), [mirror](https://polyhaven.com/a/ornate_mirror_01), [ceiling lamp](https://polyhaven.com/a/modern_ceiling_lamp_01), [tea set](https://polyhaven.com/a/tea_set_01) |
| Loft textures | [Wood floor](https://polyhaven.com/a/wood_floor), [plaster](https://polyhaven.com/a/painted_plaster_wall), [fabric](https://polyhaven.com/a/fabric_pattern_07) |
| Environments | [Studio Country Hall](https://polyhaven.com/a/studio_country_hall), [Studio Small 08](https://polyhaven.com/a/studio_small_08), [Kloofendal sky](https://polyhaven.com/a/kloofendal_48d_partly_cloudy_puresky) |

[Marble 012](https://ambientcg.com/view?id=Marble012) in `public/assets/marble` comes from [ambientCG under CC0](https://docs.ambientcg.com/license/). The separate `photoscans/marble_micro_detail.jpg` is a project-generated texture. The posters and gallery images are QuasiRay renders.

The [standalone kitchen credits](public/assets/still_life/ORBIT_CREDITS.txt) travel with the small demo.

### Glass dragon

The [glass dragon](docs/gallery/06-glass-dragon.webp) is a research render of [Khronos Dragon Attenuation](https://github.com/KhronosGroup/glTF-Sample-Assets/tree/main/Models/DragonAttenuation). The scan is © 1996 Stanford University Computer Graphics Laboratory. Conversion and cleanup are © 2017 Morgan McGuire, Computer Graphics Archive. Adobe provided the CC0 cloth backdrop. The [Stanford Graphics Library terms](https://github.com/KhronosGroup/glTF-Sample-Assets/blob/main/LICENSES/LicenseRef-Stanford-Graphics.txt) restrict commercial use of the scan and resulting images. The model is excluded from this distribution.
