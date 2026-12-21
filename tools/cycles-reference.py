"""Blender-side reference for sdk-cycles.mjs. Run in an empty background session."""
import sys,json,struct,zlib
sys.dont_write_bytecode=True
import bpy,math,base64,tempfile
from pathlib import Path
from mathutils import Matrix,Vector
from bpy_extras.object_utils import world_to_camera_view
import numpy as np

def scene(config):
    w,h=config['width'],config['height']
    def mat(values):
        return Matrix(np.asarray(values).reshape(4,4).T.tolist())
    axis=Matrix.Rotation(math.pi/2,4,'X')
    bpy.ops.wm.read_factory_settings(use_empty=True)
    pref=bpy.context.preferences.addons['cycles'].preferences
    backend=config['device']
    if backend!='CPU':
        pref.compute_device_type=backend
        pref.refresh_devices()
        device=next((d for d in pref.devices if d.type==backend),None)
        if not device:raise RuntimeError('No '+backend+' device. Choose a different CYCLES_DEVICE or CPU.')
        for d in pref.devices:d.use=d.id==device.id
    s=bpy.context.scene
    r=s.render
    r.engine='CYCLES'
    r.resolution_x=w
    r.resolution_y=h
    r.resolution_percentage=100
    r.image_settings.file_format='OPEN_EXR'
    r.image_settings.color_mode='RGBA'
    r.image_settings.color_depth='32'
    r.image_settings.exr_codec='ZIP'
    r.use_persistent_data=True
    c=s.cycles
    c.device='CPU' if backend=='CPU' else 'GPU'
    c.samples=config['reference']
    assert 8<=c.samples<=512
    c.use_adaptive_sampling=False
    c.max_bounces=c.diffuse_bounces=c.glossy_bounces=c.transmission_bounces=18
    c.sample_clamp_direct=c.sample_clamp_indirect=0.
    c.pixel_filter_type='BOX'
    c.use_denoising=True
    c.denoiser='OPENIMAGEDENOISE'
    c.denoising_input_passes='RGB_ALBEDO_NORMAL'
    c.denoising_prefilter='ACCURATE'
    c.denoising_quality='HIGH'
    s.view_layers[0].cycles.use_denoising=True
    def link(name,data):
        obj=bpy.data.objects.new(name,data)
        s.collection.objects.link(obj)
        return obj
    def geometry(name,vertices,faces):
        mesh=bpy.data.meshes.new(name)
        mesh.from_pydata(vertices,[],faces)
        mesh.update()
        obj=link(name,mesh)
        m=bpy.data.materials.new(name)
        m.use_nodes=True
        mesh.materials.append(m)
        return obj,m.node_tree

    surfaces=[]
    for part in config['surfaces']:
        def decode(key,dtype):
            return np.frombuffer(base64.b64decode(part[key]),dtype).reshape(-1,3).tolist()
        obj,tree=geometry('Surface',decode('P','<f4'),decode('F','<u4'))
        surfaces.append(obj)
        obj.matrix_world=axis@mat(part['model'])
        obj.data.polygons.foreach_set('use_smooth',np.ones(len(obj.data.polygons),dtype=bool))
        obj.data.normals_split_custom_set_from_vertices(decode('N','<f4'))
        bs=tree.nodes.get('Principled BSDF')
        bs.inputs['Base Color'].default_value=(*part['base'],1)
        bs.inputs['Roughness'].default_value=part['rough']
        bs.inputs['Transmission Weight'].default_value=part['trans']
        if part['trans']>.05:
            bs.inputs['IOR'].default_value=part['ior']
            obj.cycles.is_caustics_caster=True
            if part.get('dye') and part.get('absorption'):
                sigma=-np.log(np.maximum(part['dye'],1.e-6))/part['absorption']
                volume=tree.nodes.new('ShaderNodeVolumeAbsorption')
                density=max(1.,float(sigma.max()))
                volume.inputs['Color'].default_value=(*(1-sigma/density),1)
                volume.inputs['Density'].default_value=density
                tree.links.new(volume.outputs[0],tree.nodes.get('Material Output').inputs['Volume'])
        else:
            obj.cycles.is_caustics_receiver=True

    s.world=bpy.data.worlds.new('Sky')
    s.world.use_nodes=True
    tree=s.world.node_tree
    bg=tree.nodes.get('Background')
    tex=tree.nodes.new('ShaderNodeTexEnvironment')
    if config['sky']:
        sky=config['sky']
        sw,sh=sky['width'],sky['height']
        pixels=np.frombuffer(base64.b64decode(sky['buffer']),'<f2').reshape(sh,sw,4)
        img=bpy.data.images.new('Environment',width=sw,height=sh,float_buffer=True)
        img.colorspace_settings.name='Non-Color'
        img.pixels.foreach_set(np.ascontiguousarray(pixels[::-1],dtype='f').ravel())
        img.update()
        tex.image=img
    tree.links.new(tex.outputs['Color'],bg.inputs['Color'])
    cam=link('Eye',bpy.data.cameras.new('Eye'))
    s.camera=cam
    cam.data.sensor_fit='VERTICAL'
    cam.data.sensor_height=24
    cam.data.clip_start=.035
    cam.data.clip_end=100
    bg.inputs['Strength'].default_value=config['exposure']
    sun=link('Sun',bpy.data.lights.new('Sun','SUN'))
    sun.data.cycles.is_caustics_light=True
    if config['panel']:
        # Use an emitting plane to specify radiance directly. Local -Z
        # faces the subjects. A transparent closure keeps the environment
        # visible and the analytical source casts no shadow of its own.
        lamp=config['panel']
        x,y=lamp['width']/2,lamp['height']/2
        area,nodes=geometry('Softbox',[(-x,-y,0),(-x,y,0),(x,y,0),(x,-y,0)],[(0,1,2,3)])
        area.matrix_world=axis@mat(lamp['matrix'])
        area.visible_camera=False
        area.visible_shadow=False
        emission=nodes.nodes.new('ShaderNodeEmission')
        emission.inputs['Color'].default_value=(*lamp['color'],1)
        geom=nodes.nodes.new('ShaderNodeNewGeometry')
        power=nodes.nodes.new('ShaderNodeMath')
        power.operation='MULTIPLY_ADD'
        power.inputs[1].default_value=-lamp['radiance']
        power.inputs[2].default_value=lamp['radiance']
        nodes.links.new(geom.outputs['Backfacing'],power.inputs[0])
        nodes.links.new(power.outputs[0],emission.inputs['Strength'])
        add=nodes.nodes.new('ShaderNodeAddShader')
        nodes.links.new(emission.outputs[0],add.inputs[0])
        nodes.links.new(nodes.nodes.new('ShaderNodeBsdfTransparent').outputs[0],add.inputs[1])
        nodes.links.new(add.outputs[0],nodes.nodes.get('Material Output').inputs['Surface'])
    solar=config['sun']
    sun.data.color=solar['color']
    sun.data.energy=solar['power']
    sun.data.angle=2*math.atan(solar['radius'])
    sun.rotation_euler=(axis.to_3x3()@Vector(solar['dir'])).to_track_quat('Z','Y').to_euler()
    points=[link('Lamp',bpy.data.lights.new('Lamp','POINT')) for _ in range(3)]
    for o in points:o.data.cycles.is_caustics_light=True

    def render(path,seed):
        c.seed=seed
        r.filepath=str(path)
        bpy.ops.render.render(write_still=True)
        im=bpy.data.images.load(str(path),check_existing=False)
        try:
            assert im.size[:]==(w,h) and im.channels==4
            values=np.empty(h*w*4,dtype='f')
            im.pixels.foreach_get(values)
        finally:
            bpy.data.images.remove(im)
            path.unlink(missing_ok=True)
        return values.reshape(h,w,4)[::-1,:,:3]

    def compare(state):
        if 'models' in state:
            assert len(state['models'])==len(surfaces)
            for obj,model in zip(surfaces,state['models']):
                obj.matrix_world=axis@mat(model)
        cam.matrix_world=axis@mat(state['cam'])
        cam.data.lens=12/math.tan(math.radians(state['fov']/2))
        for o in points:o.data.energy=0
        for o,lamp in zip(points,state['lamps']):
            o.location=axis.to_3x3()@Vector(lamp['pos'])
            o.data.color=lamp['color']
            o.data.energy=lamp['power']*4*math.pi
            o.data.shadow_soft_size=lamp['radius']
        bpy.context.view_layer.update()
        error=0.
        for x,y in [(-.8,.85),(.7,.7),(.7,-.95),(-.93,-.9),(0,0)]:
            # Independent witness using the exact JS view-projection product,
            # avoiding a cancellation-prone inverse at far clipping distances.
            v=mat(state['cam'])@Vector((x*w/h*2,y*2,-5,1))
            ref=mat(state['vp'])@v
            q=world_to_camera_view(s,cam,(axis@v).to_3d())
            error=max(error,abs(q.x-.5-ref.x/ref.w*.5)*w,abs(q.y-.5-ref.y/ref.w*.5)*h)
        assert error<.002,error
        with tempfile.TemporaryDirectory(prefix='quasiray-sphere-') as tmp:
            return render(Path(tmp)/'sample.exr',337)
    return compare

# Apply the SDK preview transform in linear RGB before sRGB encoding.
def preview(rgb):
    r,g,b=np.maximum(rgb,0).transpose(2,0,1)
    def fit(x):
        v=x/.6
        return (v*(v+.0245786)-.000090537)/(v*(.983729*v+.432951)+.238081)
    l=fit(.59719*r+.35458*g+.04823*b)
    m=fit(.07600*r+.90834*g+.01566*b)
    s=fit(.02840*r+.13383*g+.83777*b)
    y=np.stack((1.60475*l-.53108*m-.07367*s,-.10208*l+1.10813*m-.00605*s,-.00327*l-.07276*m+1.07602*s),axis=-1).clip(0,1)
    return np.rint(255*np.where(y<=.0031308,y*12.92,1.055*y**(1/2.4)-.055)).astype('u1')

def chunk(t,b):
    return struct.pack('>I',len(b))+t+b+struct.pack('>I',zlib.crc32(t+b))
def png(a):
    h,w,_=a.shape
    return b'\x89PNG\r\n\x1a\n'+chunk(b'IHDR',struct.pack('>IIBBBBB',w,h,8,2,0,0,0))+chunk(b'IDAT',zlib.compress(b''.join(b'\0'+x.tobytes() for x in a)))+chunk(b'IEND',b'')

config=json.loads(sys.stdin.buffer.readline(64*1024*1024))
out=Path(config['output'])
assert (config['width'],config['height'])==(960,540)
assert len(config['states'])==6
render=scene(config)
for state in config['states']:
    rgb=render(state)
    assert np.isfinite(rgb).all()
    file=out/('cycles-'+str(int(state['frame']))+'.png')
    file.write_bytes(png(preview(rgb)))
    print('FRAME',state['frame'],[round(float(np.mean(x)),4) for x in rgb.transpose(2,0,1)],flush=True)
