/* Face controls for the fused Meshy surface. These are runtime material
   controls, not portable VRM blend shapes. The neutral albedo stays unchanged. */
import * as T from 'three';
const clamp=T.MathUtils.clamp;
export function attachFace(material,options={}) {
  const uniforms={rinEyes:{value:new T.Vector2(1,1)},rinGaze:{value:new T.Vector2()},rinMouth:{value:0},rinSmile:{value:0},rinForm:{value:0},rinBrow:{value:0}};
  // Use the unmodified face map for both lobes. The exported diffuse map had
  // already baked its 0.15 factor; do not multiply that dark map a second time.
  material.map=material.emissiveMap;material.color.setRGB(options.modern?.23:.15,options.modern?.23:.15,options.modern?.23:.15);
  material.normalMap=null;
  material.onBeforeCompile=shader=>{
    Object.assign(shader.uniforms,uniforms);
    shader.fragmentShader=shader.fragmentShader.replace('#include <common>',`#include <common>
uniform vec2 rinEyes,rinGaze;
uniform float rinMouth,rinSmile,rinForm,rinBrow;
float rinEllipse(vec2 p,vec2 r){return length(p/r);}
vec3 rinEye(sampler2D atlas,vec2 uv,vec3 color,vec2 center,float openness){
  vec2 p=uv-center;
  float region=1.-smoothstep(.93,1.15,rinEllipse(p,vec2(.058,.030)));
  if(region<.001)return color;
  float open=clamp(openness,0.,1.);
  float edge=.010*(1.-pow(clamp(p.x/.052,-1.,1.),2.));
  float lid=center.y+.010-edge*.45;
  vec2 sampleUv=uv;
  sampleUv.y=lid+(uv.y-lid)/max(open,.035);
  float aperture=1.-smoothstep(.86,1.,rinEllipse(vec2(p.x,(uv.y-lid)/max(open,.035)),vec2(.052,.023)));
  vec3 skin=texture2D(atlas,vec2(uv.x,center.y+.052)).rgb;
  vec3 eye=texture2D(atlas,sampleUv).rgb;
  float iris=1.-smoothstep(.75,1.,rinEllipse(sampleUv-center,vec2(.029,.023)));
  eye=mix(eye,texture2D(atlas,sampleUv-rinGaze*vec2(.006,.004)).rgb,iris);
  float closedLine=(1.-smoothstep(.0008,.0022,abs(uv.y-(lid-.003*(1.-pow(p.x/.053,2.))))))*(1.-smoothstep(.048,.057,abs(p.x)));
  vec3 closed=mix(skin,vec3(.045,.025,.026),closedLine);
  vec3 edited=mix(skin,eye,aperture);
  edited=mix(edited,closed,1.-smoothstep(.03,.13,open));
  float amount=1.-smoothstep(.94,1.,open);
  vec3 gazeOnly=mix(color,texture2D(atlas,uv-rinGaze*vec2(.006,.004)).rgb,iris);
  return mix(gazeOnly,mix(color,edited,region),amount);
}
vec3 rinFace(sampler2D atlas,vec2 uv){
  vec3 color=texture2D(atlas,uv).rgb;
  color=rinEye(atlas,uv,color,vec2(.409,.426),rinEyes.x);
  color=rinEye(atlas,uv,color,vec2(.577,.427),rinEyes.y);
  for(int i=0;i<2;i++){
    vec2 center=i==0?vec2(.404,.386):vec2(.569,.375);
    vec2 p=uv-center;
    float mask=(1.-smoothstep(.042,.055,abs(p.x)))*(1.-smoothstep(.010,.017,abs(p.y)));
    color=mix(color,texture2D(atlas,uv+vec2(0.,rinBrow*.006)).rgb,mask);
  }
  vec2 p=uv-vec2(.488,.550);
  float smile=clamp(rinSmile,-1.,1.);
  float open=clamp(rinMouth,0.,1.);
  float halfWidth=mix(.033,.020,clamp(-rinForm,0.,1.))*(1.+.10*max(smile,0.));
  float halfHeight=.002+open*.026;
  float center=.002+halfHeight*.28;
  float curve=smile*.004*(1.-pow(clamp(p.x/.042,-1.,1.),2.));
  vec2 q=vec2(p.x,p.y-center-curve);
  float area=1.-smoothstep(.91,1.04,rinEllipse(q,vec2(halfWidth,halfHeight)));
  float mouthRegion=(1.-smoothstep(.042,.053,abs(p.x)))*(1.-smoothstep(.026,.034,abs(p.y)));
  vec3 skin=texture2D(atlas,vec2(uv.x,.580)).rgb;
  float gradient=clamp(q.y/max(halfHeight,.002)*.5+.5,0.,1.);
  vec3 inside=mix(vec3(.045,.009,.016),vec3(.20,.035,.052),gradient);
  float tongue=(1.-smoothstep(.78,1.,rinEllipse(q-vec2(0.,halfHeight*.68),vec2(halfWidth*.65,halfHeight*.44))))*smoothstep(.25,.65,open);
  inside=mix(inside,vec3(.45,.13,.17),tongue);
  float teeth=(1.-smoothstep(.13,.24,abs(q.y/halfHeight+.72)))*(1.-smoothstep(.67,.84,abs(q.x/halfWidth)))*smoothstep(.40,.75,open);
  inside=mix(inside,vec3(.85,.79,.69),teeth);
  float mouthAmount=smoothstep(.015,.09,open);
  color=mix(color,mix(skin,inside,area),mouthRegion*mouthAmount);
  float closedCurve=.006*smile*(1.-pow(clamp(p.x/.041,-1.,1.),2.));
  float closedLip=(1.-smoothstep(.0007,.0015,abs(p.y-closedCurve)))*(1.-smoothstep(.037,.044,abs(p.x)));
  vec3 closedMouth=mix(skin,vec3(.25,.075,.065),closedLip*.70);
  float moodAmount=smoothstep(.035,.20,abs(smile-.08))*(1.-mouthAmount);
  color=mix(color,closedMouth,mouthRegion*moodAmount);
  return color;
}
`);
    shader.fragmentShader=shader.fragmentShader.replace('#include <map_fragment>',T.ShaderChunk.map_fragment.replace('vec4 sampledDiffuseColor = texture2D( map, vMapUv );','vec4 sampledDiffuseColor = vec4(rinFace(map,vMapUv),1.);'));
    shader.fragmentShader=shader.fragmentShader.replace('#include <emissivemap_fragment>',T.ShaderChunk.emissivemap_fragment.replace('vec4 emissiveColor = texture2D( emissiveMap, vEmissiveMapUv );','vec4 emissiveColor = vec4(rinFace(emissiveMap,vEmissiveMapUv),1.);'));
  };
  material.customProgramCacheKey=()=> 'rin-native-face-1';material.needsUpdate=true;
  const values={leftOpen:1,rightOpen:1,mouthOpen:0,gazeX:0,gazeY:0,smile:0};
  return {values,setExpression(next,motion={}){
    Object.assign(values,next);
    uniforms.rinEyes.value.set(clamp(next.leftOpen/.92,0,1),clamp(next.rightOpen/.92,0,1));
    uniforms.rinGaze.value.set(clamp((next.gazeX||0)+(motion.EyeLeftX||0),-1,1),clamp((next.gazeY||0)+(motion.EyeLeftY||0),-1,1));
    uniforms.rinMouth.value=clamp(next.mouthOpen||0,0,1);
    uniforms.rinSmile.value=clamp(next.smile||0,-1,1);
    uniforms.rinBrow.value=clamp((next.browLift||0)+(next.browTilt||0),-1,1);
    uniforms.rinForm.value=clamp(motion.MouthForm??((motion.VoiceFrequency??.5)-.5)/.35,-1,1);
    for(const mesh of options.meshes||[]){
      const targets=mesh.morphTargetDictionary,weights=mesh.morphTargetInfluences;if(!targets||!weights)continue;
      const wanted={JawOpen:uniforms.rinMouth.value,Smile:Math.max(0,next.smile||0),Concern:Math.max(0,-(next.smile||0))*3,BrowRaise:Math.max(0,next.browLift||0),BlinkLeft:1-uniforms.rinEyes.value.x,BlinkRight:1-uniforms.rinEyes.value.y};
      for(const [name,value]of Object.entries(wanted))if(targets[name]!==undefined)weights[targets[name]]=clamp(value,0,1);
    }
  }};
}
