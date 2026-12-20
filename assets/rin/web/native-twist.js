/* Portable counterpart of v5's Blender SWING_TWIST_Y drivers. */
import * as T from 'three';

export function createTwistRig(bones, bind) {
  const joints = [], delta = new T.Quaternion(), rotation = new T.Quaternion();
  const longitudinal = new T.Vector3(0, 1, 0);
  for (const side of ['L', 'R']) {
    for (const [region, source, factors] of [
      ['UpperArm', 'UpperArm', [-.75, -.40]],
      ['Forearm', 'Hand', [.50, 1.0]],
    ]) {
      factors.forEach((factor, index) => {
        const bone = bones[`${region}Twist${index + 1}${side}`];
        const sourceBone = bones[source + side];
        if (bone && sourceBone) joints.push({
          bone, source: sourceBone, factor, angle: 0,
          base: bind.get(bone.name), sourceBase: bind.get(sourceBone.name),
        });
      });
    }
  }
  function update() {
    for (const joint of joints) {
      delta.copy(joint.sourceBase.q).invert().multiply(joint.source.quaternion).normalize();
      // q and -q encode the same rotation. Choose the shortest signed twist;
      // at a 180-degree pure swing its axial component is undefined (zero).
      if (delta.w < 0) delta.set(-delta.x, -delta.y, -delta.z, -delta.w);
      const angle = Math.hypot(delta.y, delta.w) > 1e-8 ? 2 * Math.atan2(delta.y, delta.w) : 0;
      joint.angle = angle * joint.factor;
      rotation.setFromAxisAngle(longitudinal, joint.angle);
      joint.bone.quaternion.copy(joint.base.q).multiply(rotation);
    }
  }
  function diagnostics() {
    return joints.map(joint => ({name: joint.bone.name, angle: joint.angle}));
  }
  return {update, diagnostics};
}
