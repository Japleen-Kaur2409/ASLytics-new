// Draws one pose frame as a 3D figure: two hands and a face. A stand-in for the VRM avatar:
// same scene, camera and data flow, so swapping the figure for an avatar later
// only touches this file.

import * as THREE from "three";
import { NEUTRAL, type Expression } from "./markers";
import {
  BODY_BONE_COUNT, BONES, FACE, FRAME_SIZE, HAND_POINTS, L_ELBOW, LEFT_HAND, NUM_POINTS, R_ELBOW, RIGHT_HAND,
  type Sequence,
} from "./landmarks";

const UP = new THREE.Vector3(0, 1, 0);
const TOWARDS_CAMERA = new THREE.Vector3(0, 0, 1);

// Hands and face are drawn larger than life so handshapes and expressions read at overlay size.
// Each grows about its own anchor (wrist, face centre), so where a hand is stays true.
const HAND_SCALE = 1.6;
const FACE_SCALE = 1.3;
const FINGER_RADIUS = 0.036, KNUCKLE_RADIUS = 0.044;

// Grammatical expressions, exaggerated a little so they read at overlay size (shoulder widths).
const BROW_RAISE = 0.06, BROW_LOWER = 0.045, BROW_PINCH = 0.02, EYE_WIDEN = 0.35;
const HEAD_TURN = 0.16; // how far the features slide for a full head turn, as a share of face width

// A hand that was never tracked in a clip is stored collapsed onto the wrist (smaller than
// MIN_HAND_SIZE). It is drawn as a relaxed hand hanging from the forearm, so there are always two.
const MIN_HAND_SIZE = 0.05;
const REST_HAND_LENGTH = 0.43; // wrist to middle fingertip, in shoulder widths (dictionary median)
// Relaxed open hand in its own frame: x towards the thumb, y along the fingers, z towards the camera.
// Units of hand length; order is MediaPipe's 21 hand points.
const REST_HAND: [number, number, number][] = [
  [0, 0, 0],
  [0.18, 0.12, 0.02], [0.3, 0.25, 0.04], [0.38, 0.37, 0.06], [0.42, 0.47, 0.08],
  [0.13, 0.5, 0], [0.15, 0.7, 0.04], [0.16, 0.82, 0.09], [0.16, 0.92, 0.14],
  [0.03, 0.52, 0], [0.03, 0.74, 0.04], [0.03, 0.88, 0.1], [0.03, 0.99, 0.16],
  [-0.07, 0.49, 0], [-0.08, 0.69, 0.04], [-0.08, 0.82, 0.1], [-0.08, 0.92, 0.16],
  [-0.16, 0.44, 0], [-0.19, 0.58, 0.04], [-0.2, 0.68, 0.09], [-0.2, 0.76, 0.14],
];

// Face subset, as offsets from FACE. Must match the order in pipeline/aslytics/landmarks.py.
const LIPS_OUTER = 0, LIPS_OUTER_N = 20;
const LIPS_INNER = 20, LIPS_INNER_N = 8;
const BROW_LEFT = 28, BROW_RIGHT = 33, BROW_N = 5;
const EYE_LEFT = 38, EYE_RIGHT = 44, EYE_N = 6;
const NOSE = 50;
const FACE_POINTS = NUM_POINTS - FACE;

const SKIN = 0xf5c9a6, LIP = 0xb0413e, MOUTH = 0x3a1414, BROW = 0x33241b, EYE = 0x1e272e, NOSE_SHADE = 0xd9a882;

interface Stroke { from: number; to: number; radius: number; colour: number }

function loop(start: number, n: number, radius: number, colour: number): Stroke[] {
  return Array.from({ length: n }, (_, i) => ({ from: start + i, to: start + ((i + 1) % n), radius, colour }));
}
function line(start: number, n: number, radius: number, colour: number): Stroke[] {
  return Array.from({ length: n - 1 }, (_, i) => ({ from: start + i, to: start + i + 1, radius, colour }));
}

/** Face features drawn as thick strokes between face points (offsets from FACE). */
const FACE_STROKES: Stroke[] = [
  ...loop(LIPS_OUTER, LIPS_OUTER_N, 0.016, LIP),
  ...loop(LIPS_INNER, LIPS_INNER_N, 0.008, MOUTH),
  ...line(BROW_LEFT, BROW_N, 0.02, BROW),
  ...line(BROW_RIGHT, BROW_N, 0.02, BROW),
  ...loop(EYE_LEFT, EYE_N, 0.009, EYE),
  ...loop(EYE_RIGHT, EYE_N, 0.009, EYE),
];

// Poses are in shoulder widths, centred between the shoulders. The view runs from just above
// the head down to a hand hanging at rest, and is at least wide enough for both hands.
const VIEW_TOP = 1.25, VIEW_BOTTOM = -2.25, VIEW_MIN_HALF_WIDTH = 1.3;

export class Renderer {
  readonly canvas: HTMLCanvasElement;
  private renderer: THREE.WebGLRenderer;
  private scene = new THREE.Scene();
  private camera: THREE.OrthographicCamera;
  private bones: THREE.InstancedMesh;
  private joints: THREE.InstancedMesh;
  private strokes: THREE.InstancedMesh;
  private mouth: THREE.Mesh;
  private pupils: THREE.InstancedMesh;
  private nose: THREE.Mesh;
  private head: THREE.Mesh;
  private points = Array.from({ length: NUM_POINTS }, () => new THREE.Vector3());
  private facePoints = Array.from({ length: FACE_POINTS }, () => new THREE.Vector3());
  private matrix = new THREE.Matrix4();
  private quat = new THREE.Quaternion();
  private scale = new THREE.Vector3();
  private mid = new THREE.Vector3();
  private dir = new THREE.Vector3();
  private across = new THREE.Vector3();

  constructor(width: number, height: number) {
    this.renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
    this.renderer.setPixelRatio(Math.min(2, window.devicePixelRatio || 1));
    this.canvas = this.renderer.domElement;
    this.canvas.style.display = "block";
    this.camera = new THREE.OrthographicCamera(-1, 1, 1, -1, 0.1, 20);
    this.camera.position.set(0, (VIEW_TOP + VIEW_BOTTOM) / 2, 6);
    this.resize(width, height);

    this.scene.add(new THREE.AmbientLight(0xffffff, 1.1));
    const key = new THREE.DirectionalLight(0xffffff, 1.6);
    key.position.set(1, 2, 4);
    this.scene.add(key);

    const skin = new THREE.MeshStandardMaterial({ color: SKIN, roughness: 0.7 });
    const cylinder = new THREE.CylinderGeometry(1, 1, 1, 10);

    this.head = new THREE.Mesh(new THREE.SphereGeometry(1, 32, 20), new THREE.MeshStandardMaterial({ color: SKIN, roughness: 0.8 }));
    this.scene.add(this.head);

    // Face features sit in front of the head, drawn in this order.
    const mouthGeometry = new THREE.BufferGeometry();
    mouthGeometry.setAttribute("position", new THREE.BufferAttribute(new Float32Array(LIPS_INNER_N * 3), 3));
    mouthGeometry.setIndex(Array.from({ length: LIPS_INNER_N - 2 }, (_, i) => [0, i + 1, i + 2]).flat());
    this.mouth = new THREE.Mesh(mouthGeometry, new THREE.MeshBasicMaterial({ color: MOUTH, side: THREE.DoubleSide }));
    this.mouth.frustumCulled = false;
    this.mouth.renderOrder = 1;
    this.scene.add(this.mouth);

    this.strokes = new THREE.InstancedMesh(cylinder, new THREE.MeshBasicMaterial(), FACE_STROKES.length);
    const colour = new THREE.Color();
    FACE_STROKES.forEach((s, i) => this.strokes.setColorAt(i, colour.set(s.colour)));
    this.strokes.frustumCulled = false;
    this.strokes.renderOrder = 2;
    this.scene.add(this.strokes);

    this.pupils = new THREE.InstancedMesh(new THREE.SphereGeometry(1, 12, 8), new THREE.MeshBasicMaterial({ color: EYE }), 2);
    this.pupils.frustumCulled = false;
    this.pupils.renderOrder = 2;
    this.scene.add(this.pupils);

    this.nose = new THREE.Mesh(new THREE.SphereGeometry(1, 12, 8), new THREE.MeshStandardMaterial({ color: NOSE_SHADE, roughness: 0.8 }));
    this.nose.renderOrder = 2;
    this.scene.add(this.nose);

    // Hands are drawn last and on top of the face: a hand is never behind the head from the viewer's side.
    this.bones = new THREE.InstancedMesh(cylinder, skin, BONES.length);
    this.bones.frustumCulled = false;
    this.bones.renderOrder = 10;
    this.bones.onBeforeRender = (renderer) => renderer.clearDepth();
    this.scene.add(this.bones);

    this.joints = new THREE.InstancedMesh(new THREE.SphereGeometry(1, 10, 8), skin, FACE);
    this.joints.frustumCulled = false;
    this.joints.renderOrder = 11;
    this.scene.add(this.joints);
  }

  /** Replace a collapsed (never tracked) hand with a relaxed hand hanging from the forearm. */
  private restHand(base: number, elbow: number, thumbSide: number): void {
    const wrist = this.points[base];
    if (wrist.distanceTo(this.points[base + 9]) > MIN_HAND_SIZE) return;
    this.dir.subVectors(wrist, this.points[elbow]);
    if (this.dir.lengthSq() < 1e-8) this.dir.set(0, -1, 0);
    this.dir.normalize();
    this.across.crossVectors(this.dir, TOWARDS_CAMERA);
    if (this.across.lengthSq() < 1e-8) this.across.set(1, 0, 0);
    this.across.normalize();
    if (this.across.x * thumbSide < 0) this.across.negate(); // thumbs point in towards the body
    const origin = this.mid.copy(wrist);
    for (let i = 1; i < HAND_POINTS; i++) {
      const [x, y, z] = REST_HAND[i];
      this.points[base + i]
        .copy(origin)
        .addScaledVector(this.across, x * REST_HAND_LENGTH)
        .addScaledVector(this.dir, y * REST_HAND_LENGTH)
        .addScaledVector(TOWARDS_CAMERA, z * REST_HAND_LENGTH);
    }
  }

  /** Grow points [start, start + count) about `anchor`. */
  private enlarge(start: number, count: number, anchor: THREE.Vector3, factor: number): void {
    for (let p = start; p < start + count; p++) this.points[p].sub(anchor).multiplyScalar(factor).add(anchor);
  }

  private placeCylinder(mesh: THREE.InstancedMesh, i: number, p: THREE.Vector3, q: THREE.Vector3, radius: number): void {
    this.dir.subVectors(q, p);
    const length = this.dir.length();
    this.mid.addVectors(p, q).multiplyScalar(0.5);
    this.quat.setFromUnitVectors(UP, length > 1e-6 ? this.dir.divideScalar(length) : UP);
    this.matrix.compose(this.mid, this.quat, this.scale.set(radius, Math.max(length, 1e-4), radius));
    mesh.setMatrixAt(i, this.matrix);
  }

  /** Move the brows and turn the face for a grammatical expression (see markers.ts). */
  private express(expression: Expression, faceWidth: number): void {
    if (expression.brows !== 0) {
      const amount = Math.abs(expression.brows);
      [BROW_LEFT, BROW_RIGHT].forEach((brow) => {
        // The inner end of a brow is the one nearer the nose.
        const nose = this.facePoints[NOSE];
        const first = this.facePoints[brow], last = this.facePoints[brow + BROW_N - 1];
        const innerFirst = Math.abs(first.x - nose.x) < Math.abs(last.x - nose.x);
        for (let k = 0; k < BROW_N; k++) {
          const v = this.facePoints[brow + k];
          const inner = (innerFirst ? BROW_N - 1 - k : k) / (BROW_N - 1); // 1 at the inner end
          if (expression.brows > 0) {
            v.y += BROW_RAISE * amount;
          } else {
            // Lowered and drawn together: the inner ends drop most and move towards the nose.
            v.y -= BROW_LOWER * amount * (0.4 + 0.6 * inner);
            v.x += Math.sign(nose.x - v.x) * BROW_PINCH * amount * inner;
          }
        }
      });
      if (expression.brows > 0) {
        // Raised brows come with wider eyes.
        [EYE_LEFT, EYE_RIGHT].forEach((eye) => {
          let centre = 0;
          for (let k = 0; k < EYE_N; k++) centre += this.facePoints[eye + k].y / EYE_N;
          for (let k = 0; k < EYE_N; k++) {
            const v = this.facePoints[eye + k];
            v.y = centre + (v.y - centre) * (1 + EYE_WIDEN * amount);
          }
        });
      }
    }
    if (expression.turn !== 0) {
      // The features slide across the head, as they do when a head turns; the head itself stays put.
      const shift = expression.turn * HEAD_TURN * faceWidth;
      for (const v of this.facePoints) v.x += shift;
    }
  }

  /** Draw the pose at a fractional frame position, blending neighbouring frames. */
  draw(seq: Sequence, position: number, expression: Expression = NEUTRAL): void {
    const clamped = Math.min(Math.max(position, 0), seq.n - 1);
    const t0 = Math.floor(clamped), t1 = Math.min(seq.n - 1, t0 + 1), w = clamped - t0;
    const a = t0 * FRAME_SIZE, b = t1 * FRAME_SIZE;
    for (let p = 0; p < NUM_POINTS; p++) {
      const k = p * 3;
      // Data: y down, z towards the camera is negative. Three.js: y up, z towards the camera positive.
      this.points[p].set(
        seq.frames[a + k] * (1 - w) + seq.frames[b + k] * w,
        -(seq.frames[a + k + 1] * (1 - w) + seq.frames[b + k + 1] * w),
        -(seq.frames[a + k + 2] * (1 - w) + seq.frames[b + k + 2] * w),
      );
    }

    // Hands: always two, slightly enlarged about the wrist. The signer's left hand is on the viewer's right.
    this.restHand(LEFT_HAND, L_ELBOW, -1);
    this.restHand(RIGHT_HAND, R_ELBOW, 1);
    this.enlarge(LEFT_HAND + 1, HAND_POINTS - 1, this.points[LEFT_HAND], HAND_SCALE);
    this.enlarge(RIGHT_HAND + 1, HAND_POINTS - 1, this.points[RIGHT_HAND], HAND_SCALE);

    BONES.forEach(([from, to], i) => {
      // Shoulders, arms and torso are tracked (the hands hang off them) but not drawn.
      this.placeCylinder(this.bones, i, this.points[from], this.points[to], i < BODY_BONE_COUNT ? 0 : FINGER_RADIUS);
    });
    this.bones.instanceMatrix.needsUpdate = true;

    this.quat.identity();
    for (let p = 0; p < FACE; p++) {
      const radius = p < LEFT_HAND ? 0 : KNUCKLE_RADIUS;
      this.matrix.compose(this.points[p], this.quat, this.scale.set(radius, radius, radius));
      this.joints.setMatrixAt(p, this.matrix);
    }
    this.joints.instanceMatrix.needsUpdate = true;

    // Face: enlarged about its centre, then flattened onto a plane in front of the head.
    const centre = this.across.set(0, 0, 0);
    for (let p = FACE; p < NUM_POINTS; p++) centre.add(this.points[p]);
    centre.multiplyScalar(1 / FACE_POINTS);
    let minX = Infinity, maxX = -Infinity, minY = Infinity, maxY = -Infinity;
    for (let i = 0; i < FACE_POINTS; i++) {
      const v = this.facePoints[i].copy(this.points[FACE + i]).sub(centre).multiplyScalar(FACE_SCALE).add(centre);
      v.z = centre.z + 0.5;
      minX = Math.min(minX, v.x); maxX = Math.max(maxX, v.x);
      minY = Math.min(minY, v.y); maxY = Math.max(maxY, v.y);
    }
    const rx = Math.max(0.2, (maxX - minX) * 0.72), ry = Math.max(0.25, (maxY - minY) * 0.75);
    this.head.position.set(centre.x, centre.y + ry * 0.12, centre.z - rx);
    this.head.scale.set(rx, ry, rx);
    this.express(expression, maxX - minX);

    FACE_STROKES.forEach((s, i) => this.placeCylinder(this.strokes, i, this.facePoints[s.from], this.facePoints[s.to], s.radius));
    this.strokes.instanceMatrix.needsUpdate = true;

    const mouthPositions = this.mouth.geometry.getAttribute("position") as THREE.BufferAttribute;
    for (let i = 0; i < LIPS_INNER_N; i++) {
      const v = this.facePoints[LIPS_INNER + i];
      mouthPositions.setXYZ(i, v.x, v.y, v.z - 0.02);
    }
    mouthPositions.needsUpdate = true;

    // Pupils: at the middle of each eye, shrinking as the eye closes.
    this.quat.identity();
    [EYE_LEFT, EYE_RIGHT].forEach((eye, i) => {
      this.mid.set(0, 0, 0);
      let low = Infinity, high = -Infinity;
      for (let k = 0; k < EYE_N; k++) {
        const v = this.facePoints[eye + k];
        this.mid.add(v);
        low = Math.min(low, v.y); high = Math.max(high, v.y);
      }
      this.mid.multiplyScalar(1 / EYE_N);
      const radius = Math.min(0.028, (high - low) * 0.5);
      this.matrix.compose(this.mid, this.quat, this.scale.set(0.028, radius, 0.01));
      this.pupils.setMatrixAt(i, this.matrix);
    });
    this.pupils.instanceMatrix.needsUpdate = true;

    const nose = this.facePoints[NOSE];
    this.nose.position.set(nose.x, nose.y, nose.z);
    this.nose.scale.set(0.035, 0.03, 0.02);

    this.renderer.render(this.scene, this.camera);
  }

  /** Change the canvas size, keeping the whole figure in view. */
  resize(width: number, height: number): void {
    this.renderer.setSize(width, height);
    const halfH = Math.max((VIEW_TOP - VIEW_BOTTOM) / 2, (VIEW_MIN_HALF_WIDTH * height) / width);
    const halfW = (halfH * width) / height;
    this.camera.left = -halfW;
    this.camera.right = halfW;
    this.camera.top = halfH;
    this.camera.bottom = -halfH;
    this.camera.updateProjectionMatrix();
  }

  dispose(): void {
    this.renderer.dispose();
    this.canvas.remove();
  }
}
