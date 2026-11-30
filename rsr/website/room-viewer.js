import {MeshoptDecoder} from 'three/addons/libs/meshopt_decoder.module.js';
import * as THREE from 'three';
import {OrbitControls} from 'three/addons/controls/OrbitControls.js';
import {RoomEnvironment} from 'three/addons/environments/RoomEnvironment.js';
import {EffectComposer} from 'three/addons/postprocessing/EffectComposer.js';
import {RenderPass} from 'three/addons/postprocessing/RenderPass.js';
import {SSAOPass} from 'three/addons/postprocessing/SSAOPass.js';
import {OutputPass} from 'three/addons/postprocessing/OutputPass.js';
import {GLTFLoader} from 'three/addons/loaders/GLTFLoader.js';
export async function mountRoom(host,options){
const scene=new THREE.Scene();scene.background=new THREE.Color('#eae8df');const camera=new THREE.PerspectiveCamera(65,1,.04,80);camera.position.set(.55,2.05,.1);
const renderer=new THREE.WebGLRenderer({antialias:true});renderer.setPixelRatio(Math.min(devicePixelRatio,1.6));renderer.outputColorSpace=THREE.SRGBColorSpace;renderer.toneMapping=THREE.ACESFilmicToneMapping;renderer.toneMappingExposure=.9;renderer.shadowMap.enabled=true;renderer.shadowMap.type=THREE.PCFSoftShadowMap;host.replaceChildren(renderer.domElement);renderer.domElement.tabIndex=0;renderer.domElement.setAttribute('aria-label','Interactive reconstructed room. Drag to orbit, scroll to zoom, right-drag to pan; W A S D to move.');
const controls=new OrbitControls(camera,renderer.domElement);controls.target.set(2.2,.85,.05);controls.enableDamping=true;controls.minDistance=.15;controls.maxDistance=7;controls.maxPolarAngle=Math.PI*.94;
const limits=new THREE.Box3(new THREE.Vector3(...options.bounds.min),new THREE.Vector3(...options.bounds.max));
const pmrem=new THREE.PMREMGenerator(renderer);scene.environment=pmrem.fromScene(new RoomEnvironment(),.04).texture;scene.environmentIntensity=.28;pmrem.dispose();scene.add(new THREE.HemisphereLight(0xfffaf0,0xada38e,.65));
const lighting=await fetch('assets/models/lighting-v2.json').then(r=>r.json());
for(const entry of lighting.filter(l=>l.path.includes('downlight'))){const light=new THREE.SpotLight(0xfff7ed,25,15,Math.PI/2.4,.85,2);light.position.fromArray(entry.position);light.target.position.copy(light.position).add(new THREE.Vector3(0,-1,0));light.castShadow=true;light.shadow.mapSize.set(1536,1536);light.shadow.camera.near=.08;light.shadow.camera.far=10;light.shadow.bias=-.00015;light.shadow.normalBias=.012;light.shadow.radius=3;scene.add(light,light.target)}
const composer=new EffectComposer(renderer);composer.addPass(new RenderPass(scene,camera));const ao=new SSAOPass(scene,camera,800,500);ao.kernelRadius=.25;ao.minDistance=.001;ao.maxDistance=.08;composer.addPass(ao);composer.addPass(new OutputPass());
const badge=document.createElement('div');badge.className='room-controls';badge.innerHTML='<span>Drag to explore  |  Scroll to zoom  |  Right-drag / WASD to move</span><button type="button" class="pill">Reset view</button>';host.append(badge);
const gltf=await new GLTFLoader().setMeshoptDecoder(MeshoptDecoder).loadAsync(options.modelUrl);gltf.scene.traverse(o=>{if(o.isMesh){o.castShadow=true;o.receiveShadow=true;if(o.material){o.material.envMapIntensity=.45;o.material.needsUpdate=true}}});scene.add(gltf.scene);controls.saveState();
const boardButton=document.createElement('button');boardButton.className='pill';boardButton.textContent='Whiteboard';badge.append(boardButton);boardButton.onclick=()=>{camera.position.set(2.05,1.55,-.25);controls.target.set(2.8,1.2,-1.08);controls.update()};badge.querySelector('button').onclick=()=>controls.reset();
renderer.domElement.addEventListener('keydown',e=>{if(!['w','a','s','d','ArrowUp','ArrowDown','ArrowLeft','ArrowRight'].includes(e.key))return;e.preventDefault();const forward=new THREE.Vector3();camera.getWorldDirection(forward);forward.y=0;forward.normalize();const right=new THREE.Vector3().crossVectors(forward,camera.up);const dir=['w','ArrowUp'].includes(e.key)?forward:['s','ArrowDown'].includes(e.key)?forward.negate():['d','ArrowRight'].includes(e.key)?right:right.negate();dir.multiplyScalar(.15);camera.position.add(dir);controls.target.add(dir)});
new ResizeObserver(()=>{const w=host.clientWidth,h=matchMedia('(max-width:760px)').matches?380:540;renderer.setSize(w,h);camera.aspect=w/h;camera.fov=THREE.MathUtils.radToDeg(2*Math.atan(Math.tan(Math.PI/4)/camera.aspect));camera.updateProjectionMatrix();composer.setSize(w,h)}).observe(host);
renderer.setAnimationLoop(()=>{controls.update();camera.position.clamp(limits.min,limits.max);controls.target.clamp(limits.min,limits.max);composer.render()});
}
