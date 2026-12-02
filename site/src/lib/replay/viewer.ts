// SPDX-FileCopyrightText: Copyright (c) 2026 Skild AI and the Steel contributors
// SPDX-License-Identifier: Apache-2.0

/**
 * The replay: loads a recording (tutorials/recordings/<id>.json, or a gzip pack written by scripts/nist_replay.py),
 * rebuilds every recorded variant's shapes, plays the body poses back with a scrubber in one or more panes, and
 * draws the metric charts with a playhead. A pane can follow a body and show the recorded contacts.
 */
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { toCreasedNormals } from 'three/addons/utils/BufferGeometryUtils.js';
import { THREE, css, checkerTexture, onThemeChange, skyTexture, studioLights, studioRenderer } from '../stage3d';
import { esc } from '../dom';

interface Shape { b: number; t: number; s: number[]; x: number[]; v?: number[]; i?: number[]; m?: number; c?: string }
interface PackedMesh { v: Int16Array; vq: number; vo: number[]; i: Uint16Array | Uint32Array }
interface Particles { count: number; frames: string; radius: number; tris: number[] | null; X?: Float32Array }
/**
 * Per frame a count, then that many points and forces; `kind` (0 contact, 1 torsion, 2 rolling) is optional. With `pair`
 * (two body indices per entry) each entry is a touching pair's net force at its load centre.
 */
interface Contacts {
	fps: number; count: Uint16Array; p: Int16Array; f: Int16Array; kind?: Uint8Array; pair?: Uint8Array; pos_q: number; force_q: number;
	start?: Uint32Array;
}
interface PackedPoses { enc: 'dq16'; pos_q: number; data: Int16Array }
interface Variant {
	label: string; fps: number; ghost?: boolean; slot?: number | null; scene?: string | null; bodies: number; frames: number;
	poses: string | PackedPoses; shapes: Shape[]; metric: Record<string, number | null>[]; awake?: number[][] | null; particles?: Particles | null;
	names?: string[]; contacts?: Contacts | null; notes?: { t: number; text: string }[];
	P?: Float32Array; U?: Uint32Array;
}
interface Chart { key?: string; label: string; unit?: string; multi?: string[]; alt?: { key: string; label: string; unit?: string }; log?: boolean; scene?: string }
/**
 * Contact drawing: arrows reach `length` m at `clamp` N (default: the 95th percentile force) and stop growing there; pair
 * forces grow with the log of the force and default to the 99th percentile.
 */
interface ContactStyle { length?: number; clamp?: number; radius?: number }
export interface ReplayMeta { metric?: Chart & { charts?: Chart[] }; spacing?: number[]; fit?: string; speed?: number; contacts?: ContactStyle }
/** One pane, seen from `dir` at `distance` m; `follow` tracks `offset` (body frame) on a body with a smoothed camera. */
export interface ReplayView {
	label?: string;
	dir?: number[];
	distance?: number;
	contacts?: boolean;
	follow?: { variant?: number; body: string | number; offset?: number[]; smooth?: number };
}
interface Doc extends ReplayMeta { variants: Variant[]; meshes?: PackedMesh[] }
interface Live {
	v: Variant; root: THREE.Group; bodies: THREE.Group[]; bodyMats: Record<number, [THREE.MeshStandardMaterial | THREE.MeshBasicMaterial, THREE.Color][]>;
	col: string; sleepCol: THREE.Color; slot: number; cloth: THREE.Mesh | THREE.Points | null; pair?: Live;
	marks?: { dots: THREE.InstancedMesh; shafts: THREE.InstancedMesh; heads: THREE.InstancedMesh; frame: number };
}
interface Pane {
	el: HTMLElement; view: ReplayView; camera: THREE.PerspectiveCamera; controls: OrbitControls; contacts: boolean;
	note: HTMLElement | null; smoothed: THREE.Vector3 | null;
}

const VCOL = () => [css('--series-1'), css('--series-2'), css('--series-3'), css('--series-4')];
const CONTACT_LAYER = 1;

function decode(b64: string): Float32Array {
	const bin = atob(b64);
	const buf = new Uint8Array(bin.length);
	for (let i = 0; i < bin.length; i++) buf[i] = bin.charCodeAt(i);
	return new Float32Array(buf.buffer);
}

/** A JSON recording, or a pack: gzip of u32 header length, header JSON, padding, payload that {o, n, t} refs point into. */
async function load(src: string): Promise<Doc> {
	const r = await fetch(src);
	if (!r.ok) throw new Error(`HTTP ${r.status}`);
	if (!/\.bin$/.test(new URL(src, location.href).pathname)) return r.json();
	let bytes = new Uint8Array(await r.arrayBuffer());
	// A host may already have undone the gzip through Content-Encoding.
	if (bytes[0] === 0x1f && bytes[1] === 0x8b) {
		bytes = new Uint8Array(await new Response(new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer());
	}
	const n = new DataView(bytes.buffer).getUint32(0, true);
	const base = 4 + n;
	const types = { i16: Int16Array, u16: Uint16Array, u32: Uint32Array, f32: Float32Array, u8: Uint8Array };
	return JSON.parse(new TextDecoder().decode(bytes.subarray(4, base)), (_, x) =>
		x && typeof x === 'object' && typeof x.o === 'number' && typeof x.t === 'string' ? new types[x.t as keyof typeof types](bytes.buffer, base + x.o, x.n) : x,
	);
}

/** Int16 time deltas, channels (body, x y z qx qy qz qw) by frame, to float poses [frame, body, 7]. */
function decodeDeltas(p: PackedPoses, B: number, F: number): Float32Array {
	const out = new Float32Array(F * B * 7);
	for (let b = 0; b < B; b++) {
		for (let c = 0; c < 7; c++) {
			const row = p.data.subarray((b * 7 + c) * F, (b * 7 + c + 1) * F);
			const scale = c < 3 ? p.pos_q : 1 / 32767;
			let acc = 0;
			for (let f = 0; f < F; f++) {
				acc = ((acc + row[f] + 32768) & 0xffff) - 32768;
				out[(f * B + b) * 7 + c] = acc * scale;
			}
		}
	}
	for (let i = 0; i < F * B; i++) {
		const k = i * 7 + 3;
		const n = Math.hypot(out[k], out[k + 1], out[k + 2], out[k + 3]) || 1;
		for (let c = 0; c < 4; c++) out[k + c] /= n;
	}
	return out;
}

// Newton GeoType ids.
function geomFor(sh: Shape, meshes?: PackedMesh[]): THREE.BufferGeometry | null {
	const s = sh.s;
	if (sh.m !== undefined && meshes) {
		const m = meshes[sh.m];
		const pos = new Float32Array(m.v.length);
		for (let k = 0; k < m.v.length; k++) pos[k] = m.v[k] * m.vq + m.vo[k % 3];
		const g = new THREE.BufferGeometry();
		g.setAttribute('position', new THREE.BufferAttribute(pos, 3));
		g.setIndex(new THREE.BufferAttribute(m.i, 1));
		// Decimated meshes read better smooth, with hard edges kept above 35 degrees.
		return toCreasedNormals(g, (35 * Math.PI) / 180);
	}
	switch (sh.t) {
		case 3: return new THREE.SphereGeometry(s[0], 32, 20);
		case 4: { const g = new THREE.CapsuleGeometry(s[0], 2 * s[1], 8, 20); g.rotateX(Math.PI / 2); return g; }
		case 5: { const g = new THREE.SphereGeometry(1, 28, 18); g.scale(s[0], s[1], s[2]); return g; }
		case 6: { const g = new THREE.CylinderGeometry(s[0], s[0], 2 * s[1], 36); g.rotateX(Math.PI / 2); return g; }
		case 7: return new THREE.BoxGeometry(2 * s[0], 2 * s[1], 2 * s[2]);
		case 8: case 10: {
			if (!sh.v || !sh.i) return null;
			const g = new THREE.BufferGeometry();
			g.setAttribute('position', new THREE.Float32BufferAttribute(sh.v, 3));
			g.setIndex(sh.i);
			g.scale(s[0], s[1], s[2]);
			const flat = g.toNonIndexed();
			flat.computeVertexNormals();
			return flat;
		}
		case 9: { const g = new THREE.ConeGeometry(s[0], 2 * s[1], 32); g.rotateX(Math.PI / 2); return g; }
	}
	return null;
}

export async function mountReplay(root: HTMLElement): Promise<void> {
	const q = <T extends HTMLElement = HTMLElement>(sel: string) => root.querySelector<T>(sel)!;
	const stage = q('.stage');
	const status = q('.status');
	const readout = q('.readout');
	const chartwrap = q('.chartwrap');
	const playBtn = q<HTMLButtonElement>('.play');
	const scrub = q<HTMLInputElement>('.scrub');
	const timeEl = q('.time');
	const meta: ReplayMeta = JSON.parse(root.dataset.meta || '{}');
	const views: ReplayView[] = JSON.parse(root.dataset.views || '[{}]');

	const renderer = studioRenderer({ preserveDrawingBuffer: true });
	if (!renderer) {
		stage.insertAdjacentHTML('beforeend', '<p class="nogl">The replay needs WebGL, which this browser did not provide.</p>');
		return;
	}
	renderer.shadowMap.enabled = true;
	renderer.shadowMap.type = THREE.PCFSoftShadowMap;
	// Several panes share one shadow map per frame.
	renderer.shadowMap.autoUpdate = false;
	renderer.setScissorTest(true);
	stage.insertBefore(renderer.domElement, stage.firstChild);
	const scene = new THREE.Scene();
	const panes: Pane[] = [...root.querySelectorAll<HTMLElement>('.pane')].map((el, i) => {
		const camera = new THREE.PerspectiveCamera(38, 2, 0.01, 200);
		camera.up.set(0, 0, 1);
		const controls = new OrbitControls(camera, el);
		controls.enableDamping = true;
		// Vertical swipes scroll the page on touch screens; sideways drags orbit.
		el.style.touchAction = 'pan-y';
		const view = views[i] || {};
		return { el, view, camera, controls, contacts: !!view.contacts, note: el.querySelector<HTMLElement>('.pnote'), smoothed: null };
	});
	const camera = panes[0].camera;
	const overview = !panes[0].view.follow;
	const sun = studioLights(scene);
	sun.castShadow = true;
	sun.shadow.mapSize.set(2048, 2048);
	let world = new THREE.Group();
	scene.add(world);

	if (root.dataset.lazy !== undefined) {
		await new Promise<void>((resolve) => {
			const io = new IntersectionObserver((e) => {
				if (!e[0].isIntersecting) return;
				io.disconnect();
				resolve();
			}, { rootMargin: '400px 0px' });
			io.observe(stage);
		});
	}
	let doc: Doc;
	try {
		status.textContent = 'Loading the recording…';
		doc = { ...meta, ...(await load(root.dataset.src!)) };
		status.textContent = '';
	} catch (e) {
		status.textContent = `The recording could not load (${(e as Error).message}). Reload the page to try again.`;
		return;
	}
	doc.variants.forEach((v) => {
		v.P = typeof v.poses === 'string' ? decode(v.poses) : decodeDeltas(v.poses, v.bodies, v.frames);
		if (v.particles) v.particles.X = decode(v.particles.frames);
		const c = v.contacts;
		if (c) {
			c.start = new Uint32Array(c.count.length + 1);
			c.count.forEach((n, k) => (c.start![k + 1] = c.start![k] + n));
		}
	});
	const hasContacts = doc.variants.some((v) => v.contacts);
	const pairs = doc.variants.some((v) => v.contacts?.pair);
	// Each pair's force and load centre, averaged with these weights over the frames around the shown one, for display only.
	const HOLD = [1, 2, 3, 2, 1];
	const held = new Map<number, { f: THREE.Vector3; p: THREE.Vector3; load: number }>();
	const style = { length: 0.05, radius: 0.0022, ...doc.contacts };
	if (hasContacts && !style.clamp) {
		const mags: number[] = [];
		doc.variants.forEach((v) => {
			const c = v.contacts;
			if (!c) return;
			for (let k = 0; k < c.f.length; k += 3) mags.push(Math.hypot(c.f[k], c.f[k + 1], c.f[k + 2]) * c.force_q);
		});
		mags.sort((a, b) => a - b);
		style.clamp = Math.max(1e-3, mags[Math.floor((pairs ? 0.99 : 0.95) * (mags.length - 1))] || 1);
	}
	panes.forEach((P) => {
		const btn = P.el.querySelector<HTMLButtonElement>('.ctoggle');
		if (!btn || !hasContacts) return;
		btn.hidden = false;
		// Clicks reach the button instead of starting an orbit on the pane.
		btn.addEventListener('pointerdown', (e) => e.stopPropagation());
		btn.addEventListener('click', () => {
			P.contacts = !P.contacts;
			showContacts(P);
		});
		showContacts(P);
	});
	function showContacts(P: Pane) {
		P.camera.layers.set(0);
		if (P.contacts) P.camera.layers.enable(CONTACT_LAYER);
		P.el.querySelector('.ctoggle')?.setAttribute('aria-pressed', String(P.contacts));
		const key = P.el.querySelector<HTMLElement>('.ckey');
		if (!key) return;
		key.hidden = !P.contacts;
		const kinds = doc.variants.some((v) => v.contacts?.kind);
		key.innerHTML =
			(pairs
				? `<i style="background:${css('--fg')}"></i>load centre <i style="background:${css('--hot-fill')}"></i>net force per pair, log scale to ${style.clamp!.toPrecision(2)} N`
				: `<i style="background:${css('--fg')}"></i>point <i style="background:${css('--hot-fill')}"></i>force, full length at ${style.clamp!.toPrecision(2)} N`) +
			(kinds ? ` <i style="background:${css('--series-3')}"></i>torsion <i style="background:${css('--series-4')}"></i>rolling` : '');
	}

	let variants: Live[] = [];
	let t = 0, T = 1, playing = true, speed = doc.speed || 1, last = performance.now();
	let fitBox = new THREE.Box3();

	const slotOf = (v: Variant, k: number) => (v.slot !== null && v.slot !== undefined ? v.slot : k);
	const variantOffset = (v: Variant, k: number) => {
		const sp = doc.spacing || [0, 0.6, 0];
		const n = new Set(doc.variants.map((x, i) => slotOf(x, i))).size;
		const c = slotOf(v, k) - (n - 1) / 2;
		return new THREE.Vector3(sp[0] * c, sp[1] * c, sp[2] * c);
	};

	function build(keepCamera: boolean) {
		world.traverse((o) => {
			const m = o as THREE.Mesh;
			m.geometry?.dispose();
			(m.material as THREE.Material | undefined)?.dispose?.();
		});
		scene.remove(world);
		world = new THREE.Group();
		scene.add(world);
		(scene.background as THREE.Texture | null)?.dispose?.();
		scene.background = skyTexture();
		const cols = VCOL();
		const staticCol = new THREE.Color(css('--static'));
		const sleepCol = new THREE.Color(css('--sleep'));
		fitBox = new THREE.Box3();
		let groundZ: number | null = null;
		variants = [];
		// Within each scene the last run is the subject (green); the others are blue, orange and violet.
		const compare = [cols[0], cols[2], cols[3]];
		const sceneSlots: Record<string, number[]> = {};
		doc.variants.forEach((x, i) => {
			const key = x.scene || '';
			(sceneSlots[key] ||= []);
			if (!sceneSlots[key].includes(slotOf(x, i))) sceneSlots[key].push(slotOf(x, i));
		});
		const colorOf = (slot: number, sc?: string | null) => {
			const list = sceneSlots[sc || ''] || [slot];
			return slot === list[list.length - 1] ? cols[1] : compare[list.indexOf(slot) % 3];
		};
		const diverge = doc.variants.some((x) => x.ghost);
		const meshGeo = new Map<number, THREE.BufferGeometry>();
		doc.variants.forEach((v, k) => {
			const slot = slotOf(v, k);
			// With sleep flags, awake bodies are green so blue-gray can mean asleep.
			const col = new THREE.Color(v.awake ? cols[1] : diverge ? cols[0] : colorOf(slot, v.scene));
			const vroot = new THREE.Group();
			vroot.position.copy(variantOffset(v, k));
			world.add(vroot);
			const bodies: THREE.Group[] = [];
			for (let b = 0; b < v.bodies; b++) {
				const g = new THREE.Group();
				vroot.add(g);
				bodies.push(g);
			}
			const bodyMats: Live['bodyMats'] = {};
			v.shapes.forEach((sh) => {
				if (sh.t === 1) {
					groundZ = sh.x[2];
					return;
				}
				const isStatic = sh.b < 0;
				if (v.ghost && isStatic) return;
				let geo = sh.m !== undefined ? meshGeo.get(sh.m) : undefined;
				if (!geo) geo = geomFor(sh, doc.meshes) ?? undefined;
				if (!geo) return;
				if (sh.m !== undefined) meshGeo.set(sh.m, geo);
				const shade = sh.c ? new THREE.Color(sh.c) : isStatic ? staticCol.clone() : col.clone().offsetHSL(0, 0, ((sh.b * 0.137) % 0.08) - 0.04);
				const mat = v.ghost
					? new THREE.MeshBasicMaterial({ color: new THREE.Color(css('--fg')), wireframe: true, transparent: true, opacity: 0.55 })
					: new THREE.MeshStandardMaterial({ color: shade, roughness: 0.45, metalness: 0.05, side: sh.t === 8 ? THREE.DoubleSide : THREE.FrontSide });
				const mesh = new THREE.Mesh(geo, mat);
				mesh.castShadow = !v.ghost;
				mesh.receiveShadow = true;
				mesh.position.set(sh.x[0], sh.x[1], sh.x[2]);
				mesh.quaternion.set(sh.x[3], sh.x[4], sh.x[5], sh.x[6]);
				if (isStatic) vroot.add(mesh);
				else {
					bodies[sh.b].add(mesh);
					(bodyMats[sh.b] ||= []).push([mat, shade.clone()]);
				}
			});
			// Awake-flag runs chart in green unless their scene compares several runs.
			const key = v.awake && (sceneSlots[v.scene || ''] || []).length < 2 ? cols[1] : colorOf(slot, v.scene);
			// Deformables from a coupled solver: a triangle mesh when given, else points.
			let cloth: Live['cloth'] = null;
			if (v.particles) {
				const n = v.particles.count;
				const geo = new THREE.BufferGeometry();
				geo.setAttribute('position', new THREE.Float32BufferAttribute(new Float32Array(n * 3), 3));
				if (v.particles.tris) {
					geo.setIndex(v.particles.tris);
					cloth = new THREE.Mesh(geo, new THREE.MeshStandardMaterial({ color: new THREE.Color(cols[2]), roughness: 0.8, side: THREE.DoubleSide }));
					cloth.castShadow = cloth.receiveShadow = true;
				} else {
					cloth = new THREE.Points(geo, new THREE.PointsMaterial({ color: new THREE.Color(cols[2]), size: 2 * (v.particles.radius || 0.01) }));
				}
				cloth.frustumCulled = false;
				vroot.add(cloth);
			}
			variants.push({ v, root: vroot, bodies, bodyMats, col: '#' + new THREE.Color(key).getHexString(), sleepCol, slot, cloth, marks: v.contacts ? contactMarks(v.contacts, vroot) : undefined });
		});
		// Pair each run with its ghost rerun to show per-body divergence.
		variants.forEach((V) => {
			if (!V.v.ghost) return;
			const A = variants.find((W) => !W.v.ghost && W.slot === V.slot);
			if (A) A.pair = V;
		});
		readout.hidden = !variants.some((V) => V.pair);
		if (groundZ !== null) {
			const size = 30;
			const tex = checkerTexture(); // 0.5 m tiles
			tex.repeat.set(size, size);
			const g = new THREE.Mesh(new THREE.PlaneGeometry(size, size), new THREE.MeshStandardMaterial({ map: tex, roughness: 1, metalness: 0 }));
			g.position.z = groundZ - 0.0005;
			g.receiveShadow = true;
			world.add(g);
		}
		T = Math.max(...doc.variants.map((v) => (v.frames - 1) / v.fps));
		// Frame the motion: the start pose plus later poses, leaving out bodies that fly far away.
		setPose(doc.fit === 'end' ? T : 0);
		world.updateMatrixWorld(true);
		variants.forEach((V) => V.root.traverse((o) => (o as THREE.Mesh).isMesh && fitBox.expandByObject(o)));
		const c0 = fitBox.getCenter(new THREE.Vector3());
		const reach = 0.4 + fitBox.getSize(new THREE.Vector3()).length();
		(doc.fit === 'end' ? [] : [T / 3, (2 * T) / 3, T]).forEach((time) => {
			setPose(time);
			world.updateMatrixWorld(true);
			variants.forEach((V) =>
				V.root.traverse((o) => {
					if (!(o as THREE.Mesh).isMesh) return;
					const b = new THREE.Box3().setFromObject(o);
					if (b.getCenter(new THREE.Vector3()).distanceTo(c0) < reach) fitBox.union(b);
				}),
			);
		});
		setPose(Math.min(t, T));
		if (!keepCamera) fitCamera();
		buildLabels();
		drawCharts();
	}

	// Instanced dots and arrows for one variant's contacts, drawn through the geometry on the contact layer only.
	function contactMarks(c: Contacts, parent: THREE.Group): Live['marks'] {
		let most = 1;
		// A smoothed pair frame draws every pair of its window.
		const span = c.pair ? HOLD.length : 1;
		for (let k = 0; k < c.count.length; k++) most = Math.max(most, c.start![Math.min(c.count.length, k + span)] - c.start![k]);
		// Row kinds tint the arrows per instance, which multiplies the material colour.
		const mat = (token: string) =>
			new THREE.MeshBasicMaterial({ color: new THREE.Color(c.kind && token === '--hot-fill' ? '#ffffff' : css(token)), depthTest: false, transparent: true, opacity: 0.9 });
		const r = style.radius;
		const shaft = new THREE.CylinderGeometry(r * 0.45, r * 0.45, 1, 8).translate(0, 0.5, 0);
		const head = new THREE.ConeGeometry(r * 1.3, r * 4, 12).translate(0, -r * 2, 0);
		const make = (g: THREE.BufferGeometry, token: string) => {
			const m = new THREE.InstancedMesh(g, mat(token), most);
			m.count = 0;
			m.frustumCulled = false;
			m.renderOrder = 10;
			m.layers.set(CONTACT_LAYER);
			if (c.kind) m.instanceColor = new THREE.InstancedBufferAttribute(new Float32Array(most * 3), 3);
			parent.add(m);
			return m;
		};
		return { dots: make(new THREE.SphereGeometry(r, 12, 8), '--fg'), shafts: make(shaft, '--hot-fill'), heads: make(head, '--hot-fill'), frame: -1 };
	}

	const mtx = new THREE.Matrix4(), quat = new THREE.Quaternion(), up = new THREE.Vector3(0, 1, 0);
	const pos = new THREE.Vector3(), dirV = new THREE.Vector3(), one = new THREE.Vector3(1, 1, 1), scl = new THREE.Vector3();
	function drawContacts(V: Live, time: number) {
		const c = V.v.contacts, M = V.marks;
		if (!c || !M) return;
		const frame = Math.min(c.count.length - 1, Math.max(0, Math.round(time * c.fps)));
		if (frame === M.frame) return;
		M.frame = frame;
		if (c.pair) {
			drawPairs(c, M, frame);
			return;
		}
		const kindCol = [new THREE.Color(css('--hot-fill')), new THREE.Color(css('--series-3')), new THREE.Color(css('--series-4'))];
		let arrows = 0;
		const n = c.count[frame], s0 = c.start![frame];
		for (let k = 0; k < n; k++) {
			const i = (s0 + k) * 3;
			pos.set(c.p[i] * c.pos_q, c.p[i + 1] * c.pos_q, c.p[i + 2] * c.pos_q);
			M.dots.setMatrixAt(k, mtx.makeTranslation(pos));
			dirV.set(c.f[i], c.f[i + 1], c.f[i + 2]).multiplyScalar(c.force_q);
			const mag = dirV.length();
			if (mag < 1e-4) continue;
			const len = (style.length * Math.min(mag, style.clamp!)) / style.clamp!;
			quat.setFromUnitVectors(up, dirV.normalize());
			M.shafts.setMatrixAt(arrows, mtx.compose(pos, quat, scl.set(1, len, 1)));
			M.heads.setMatrixAt(arrows, mtx.compose(pos.clone().addScaledVector(dirV, len), quat, one));
			if (c.kind) {
				const kc = kindCol[c.kind[s0 + k]] || kindCol[0];
				M.shafts.setColorAt(arrows, kc);
				M.heads.setColorAt(arrows, kc);
			}
			arrows++;
		}
		M.dots.count = n;
		M.shafts.count = M.heads.count = arrows;
		[M.dots, M.shafts, M.heads].forEach((m) => {
			m.instanceMatrix.needsUpdate = true;
			if (m.instanceColor) m.instanceColor.needsUpdate = true;
		});
	}

	function drawPairs(c: Contacts, M: NonNullable<Live['marks']>, frame: number) {
		held.clear();
		let weights = 0;
		HOLD.forEach((w, j) => {
			const k = frame + j - (HOLD.length >> 1);
			if (k < 0 || k >= c.count.length) return;
			weights += w;
			for (let e = c.start![k]; e < c.start![k + 1]; e++) {
				const id = c.pair![2 * e] * 256 + c.pair![2 * e + 1];
				let h = held.get(id);
				if (!h) held.set(id, (h = { f: new THREE.Vector3(), p: new THREE.Vector3(), load: 0 }));
				dirV.set(c.f[3 * e], c.f[3 * e + 1], c.f[3 * e + 2]).multiplyScalar(c.force_q);
				const load = w * dirV.length();
				h.f.addScaledVector(dirV, w);
				h.p.addScaledVector(pos.set(c.p[3 * e], c.p[3 * e + 1], c.p[3 * e + 2]).multiplyScalar(c.pos_q), load);
				h.load += load;
			}
		});
		// Lengths follow log(1 + 64 F / clamp), so forces from about clamp / 64 up to clamp stay apart.
		const scale = Math.log1p(64);
		let dots = 0, arrows = 0;
		held.forEach((h) => {
			if (h.load <= 0) return;
			pos.copy(h.p).divideScalar(h.load);
			M.dots.setMatrixAt(dots++, mtx.makeTranslation(pos));
			dirV.copy(h.f).divideScalar(weights);
			const mag = dirV.length();
			if (mag < 1e-4) return;
			const len = style.length * Math.min(1, Math.log1p((64 * mag) / style.clamp!) / scale);
			quat.setFromUnitVectors(up, dirV.normalize());
			M.shafts.setMatrixAt(arrows, mtx.compose(pos, quat, scl.set(1, len, 1)));
			M.heads.setMatrixAt(arrows++, mtx.compose(pos.clone().addScaledVector(dirV, len), quat, one));
		});
		M.dots.count = dots;
		M.shafts.count = M.heads.count = arrows;
		[M.dots, M.shafts, M.heads].forEach((m) => (m.instanceMatrix.needsUpdate = true));
	}

	function fitCamera() {
		panes.forEach((P) => (P.view.follow ? fitFollow(P) : fitOverview(P)));
		// The lights frame the whole scene even when every pane follows a body.
		if (!panes.some((P) => !P.view.follow)) fitOverview(null);
	}

	function fitFollow(P: Pane) {
		P.smoothed = followPoint(P);
		if (!P.smoothed) return;
		const d = P.view.distance ?? 0.4;
		const dir = new THREE.Vector3(...((P.view.dir as [number, number, number]) || [0.35, -1, 0.75])).normalize();
		P.camera.position.copy(P.smoothed).addScaledVector(dir, d);
		P.camera.near = d / 100;
		P.camera.far = d * 400;
		P.camera.updateProjectionMatrix();
		P.controls.target.copy(P.smoothed);
		P.controls.update();
	}

	// The followed point at the current pose, in world coordinates.
	function followPoint(P: Pane): THREE.Vector3 | null {
		const F = P.view.follow!;
		const V = variants[F.variant ?? 0];
		if (!V) return null;
		const b = typeof F.body === 'number' ? F.body : (V.v.names || []).indexOf(F.body);
		const g = V.bodies[b];
		if (!g) return null;
		g.updateWorldMatrix(true, false);
		return new THREE.Vector3(...((F.offset as [number, number, number]) || [0, 0, 0])).applyMatrix4(g.matrixWorld);
	}

	function fitOverview(P: Pane | null) {
		const camera = (P ?? panes[0]).camera;
		const c = fitBox.getCenter(new THREE.Vector3());
		const s = fitBox.getSize(new THREE.Vector3());
		const sp = doc.spacing || [0, 0.6, 0];
		const alongY = Math.abs(sp[1]) >= Math.abs(sp[0]) && !(sp[0] === 0 && sp[1] === 0 && s.x > s.y * 1.3);
		const width = alongY ? s.y : s.x, depth = alongY ? s.x : s.y;
		const aspect = camera.aspect || 2;
		const halfW = Math.max(0.25, width * 0.55), halfH = Math.max(0.2, Math.max(s.z, depth * 0.5) * 0.62);
		const fovV = (camera.fov * Math.PI) / 180;
		const dist = P?.view.distance ?? Math.max(halfH / Math.tan(fovV / 2), halfW / (Math.tan(fovV / 2) * aspect)) * 1.15 + depth * 0.5;
		const r = Math.max(halfW, halfH);
		// A higher view looks into containers such as the determinism bins.
		const lift = doc.fit === 'end' ? 1.1 : 0.42;
		const dir = (P?.view.dir ? new THREE.Vector3(...(P.view.dir as [number, number, number])) : alongY ? new THREE.Vector3(-1.0, -0.2, lift) : new THREE.Vector3(0.2, -1.0, lift)).normalize();
		if (P) {
			camera.position.copy(c).addScaledVector(dir, dist);
			camera.near = dist / 200;
			camera.far = dist * 40;
			camera.updateProjectionMatrix();
			P.controls.target.copy(c);
			P.controls.update();
		}
		sun.target.position.copy(c);
		sun.position.copy(c).add(new THREE.Vector3(-0.4, -0.25, 0.85).multiplyScalar(7 * r));
		scene.fog = new THREE.Fog(new THREE.Color(css('--stage')), dist * 6, dist * 25);
		const sc = sun.shadow.camera;
		const e = r * 2.4;
		sc.left = -e; sc.right = e; sc.top = e; sc.bottom = -e; sc.near = 0.1; sc.far = 20 * r + 10;
		sc.updateProjectionMatrix();
		// About one shadow texel of normal offset keeps large flat faces free of acne.
		sun.shadow.normalBias = (2 * e) / sun.shadow.mapSize.x;
	}

	// Draws the poses at `time` without moving the playback clock `t`.
	function setPose(time: number) {
		variants.forEach((V) => {
			const v = V.v;
			const f = Math.min(v.frames - 1, Math.max(0, time * v.fps));
			const f0 = Math.floor(f), f1 = Math.min(v.frames - 1, f0 + 1), a = f - f0;
			const B = v.bodies, P = v.P!;
			for (let b = 0; b < B; b++) {
				const i0 = (f0 * B + b) * 7, i1 = (f1 * B + b) * 7;
				const g = V.bodies[b];
				g.position.set(P[i0] + (P[i1] - P[i0]) * a, P[i0 + 1] + (P[i1 + 1] - P[i0 + 1]) * a, P[i0 + 2] + (P[i1 + 2] - P[i0 + 2]) * a);
				const q0 = new THREE.Quaternion(P[i0 + 3], P[i0 + 4], P[i0 + 5], P[i0 + 6]);
				g.quaternion.copy(q0.slerp(new THREE.Quaternion(P[i1 + 3], P[i1 + 4], P[i1 + 5], P[i1 + 6]), a));
			}
			if (V.cloth && v.particles?.X) {
				const X = v.particles.X, n = v.particles.count;
				const attr = V.cloth.geometry.attributes.position as THREE.BufferAttribute;
				const pos = attr.array as Float32Array;
				const i0 = f0 * n * 3, i1 = f1 * n * 3;
				for (let k = 0; k < n * 3; k++) pos[k] = X[i0 + k] + (X[i1 + k] - X[i0 + k]) * a;
				attr.needsUpdate = true;
				if ((V.cloth as THREE.Mesh).isMesh) V.cloth.geometry.computeVertexNormals();
			}
			if (v.awake) {
				const aw = v.awake[Math.min(v.awake.length - 1, Math.round(f))] || [];
				for (const b in V.bodyMats) V.bodyMats[b].forEach(([m, base]) => m.color.copy(aw[+b] === 0 ? V.sleepCol : base));
			}
		});
		const pairs = variants.filter((V) => V.pair);
		if (pairs.length) {
			const hot = new THREE.Color(css('--hot-fill'));
			readout.innerHTML = pairs
				.map((V) => {
					const A = V.v, Bv = V.pair!.v;
					const fr = Math.min(A.frames - 1, Bv.frames - 1, Math.round(time * A.fps));
					let worst = 0, identical = true;
					const AU = A.U || (A.U = new Uint32Array(A.P!.buffer));
					const BU = Bv.U || (Bv.U = new Uint32Array(Bv.P!.buffer));
					for (let b = 0; b < A.bodies; b++) {
						const i = (fr * A.bodies + b) * 7;
						let same = true;
						for (let k = 0; k < 7; k++) if (AU[i + k] !== BU[i + k]) same = false;
						const d = Math.hypot(A.P![i] - Bv.P![i], A.P![i + 1] - Bv.P![i + 1], A.P![i + 2] - Bv.P![i + 2]) * 1000;
						identical = identical && same;
						worst = Math.max(worst, d);
						// Neutral when identical, green as the divergence grows from 1 µm to 10 cm.
						const al = same ? 0 : Math.min(1, Math.max(0.15, (Math.log10(Math.max(d, 1e-3)) + 3) / 5));
						(V.bodyMats[b] || []).forEach(([m, base]) => m.color.copy(base).lerp(hot, al));
					}
					const label = A.label.replace(/, run \d+$/, '');
					return `<div><span>${esc(label)}</span>${identical ? '<b>0</b> · bitwise identical' : `max divergence <b>${worst >= 10 ? worst.toFixed(0) : worst.toPrecision(2)} mm</b>`}</div>`;
				})
				.join('');
		}
		timeEl.textContent = `${time.toFixed(time < 1 ? 3 : 2)} s / ${T.toFixed(2)} s`;
		scrub.value = String(Math.round((1000 * time) / T));
		root.querySelectorAll<SVGLineElement>('.playhead').forEach((l) => {
			const span = +l.dataset.t! || T;
			const x = +l.dataset.x0! + +l.dataset.w! * Math.min(1, time / span);
			l.setAttribute('x1', String(x));
			l.setAttribute('x2', String(x));
		});
		variants.forEach((V) => drawContacts(V, time));
		const noteAt = (v: Variant) => (v.notes || []).filter((x) => x.t <= time + 1e-6).pop()?.text ?? '';
		panes.forEach((P) => {
			const k = P.view.follow?.variant ?? 0;
			// The overview's status line already carries the first variant's notes.
			if (P.note) P.note.textContent = overview && P !== panes[0] && k === 0 ? '' : noteAt(variants[k]?.v ?? doc.variants[0]);
		});
		const aw = variants.length && variants[0].v.awake ? variants[0].v : null;
		if (aw) {
			const m = aw.metric[Math.min(aw.metric.length - 1, Math.round(time * aw.fps))];
			status.textContent = m ? `awake bodies: ${m.awake_bodies} of ${aw.bodies} · blue is asleep` : '';
		} else status.textContent = overview && variants.length && !panes[0].note ? noteAt(variants[0].v) : '';
	}

	const labels = q('.labels');
	function buildLabels() {
		if (!overview || panes.length > 1) return;
		labels.innerHTML = variants
			.map((V, i) =>
				V.v.ghost ? '' : `<div class="vlabel" data-i="${i}"><i style="background:${V.col}"></i>${esc(V.pair ? V.v.label.replace(/, run 1$/, ' (solid A, wireframe B)') : V.v.label)}</div>`,
			)
			.join('');
	}
	function placeLabels() {
		const w = panes[0].el.clientWidth, h = panes[0].el.clientHeight;
		const placed: { x: number; y: number; w: number }[] = [];
		labels.querySelectorAll<HTMLElement>('.vlabel').forEach((el) => {
			const V = variants[+el.dataset.i!];
			if (!V) return;
			const box = new THREE.Box3();
			V.root.traverse((o) => (o as THREE.Mesh).isMesh && box.expandByObject(o));
			if (box.isEmpty()) return;
			const p = new THREE.Vector3((box.min.x + box.max.x) / 2, (box.min.y + box.max.y) / 2, Math.max(box.min.z, -0.05)).project(camera);
			const lw = el.offsetWidth || 120;
			const x = Math.max(lw / 2 + 4, Math.min(w - lw / 2 - 4, ((p.x + 1) / 2) * w));
			let y = Math.max(30, ((1 - p.y) / 2) * h + 10);
			// Push down past labels already placed so none overlap.
			for (let guard = 0; guard < 20 && placed.some((r) => Math.abs(r.x - x) < (r.w + lw) / 2 + 4 && Math.abs(r.y - y) < 24); guard++) y += 24;
			placed.push({ x, y, w: lw });
			el.style.left = x + 'px';
			el.style.top = Math.min(h - 26, y) + 'px';
		});
	}

	// ---------- charts
	const series = (v: Variant, key: string) => v.metric.map((m) => (m && m[key] !== undefined ? m[key] : null));
	function nice(lo: number, hi: number, n: number) {
		const step0 = (hi - lo) / n;
		const mag = Math.pow(10, Math.floor(Math.log10(step0)));
		const step = [1, 2, 2.5, 5, 10].map((m) => m * mag).find((s) => s >= step0) || mag * 10;
		const out: number[] = [];
		for (let v = Math.ceil(lo / step) * step; v <= hi + 1e-12; v += step) out.push(+v.toFixed(10));
		return out;
	}
	const fmt = (v: number) => {
		const a = Math.abs(v);
		return a >= 10 ? v.toFixed(0) : a >= 1 ? v.toFixed(1) : a === 0 ? '0' : v.toPrecision(2);
	};
	const fmt3 = (v: number | null | undefined) => {
		if (v === undefined || v === null || !isFinite(v)) return '–';
		const a = Math.abs(v);
		return a >= 100 ? v.toFixed(1) : a >= 1 ? v.toFixed(2) : a === 0 ? '0' : v.toPrecision(3);
	};
	interface Line { d: (number | null)[]; c: string; fps: number; dash?: boolean }
	function chartSVG(title: string, lines: Line[], small: boolean, log?: boolean) {
		// Each chart spans its own runs' duration; the width follows the container so text stays legible.
		const tspan = Math.max(...lines.map((L) => (L.d.length - 1) / L.fps), 1e-6);
		const W = Math.max(320, Math.min(900, chartwrap.clientWidth || 900));
		const H = small ? 200 : W < 600 ? 210 : 230;
		const pad = { l: 58, r: 16, t: 12, b: 28 };
		// Log scale: values become decades, and exact zeros sit on a marked floor one decade below the smallest value.
		let floor = 0;
		if (log) {
			const pos = lines.flatMap((L) => L.d.filter((x): x is number => x !== null && x > 0));
			floor = Math.floor(Math.log10(pos.length ? Math.min(...pos) : 1e-3)) - 1;
			lines = lines.map((L) => ({ ...L, d: L.d.map((x) => (x === null ? null : x > 0 ? Math.log10(x) : floor)) }));
		}
		const ys = lines.flatMap((L) => L.d.filter((x): x is number => x !== null && isFinite(x)));
		if (!ys.length) return '';
		let lo = Math.min(...ys), hi = Math.max(...ys);
		if (hi - lo < 1e-9) { lo -= 0.5; hi += 0.5; }
		const span = hi - lo;
		lo -= span * 0.06;
		hi += span * 0.06;
		const X = (s: number) => pad.l + (W - pad.l - pad.r) * (s / tspan);
		const Y = (y: number) => pad.t + (H - pad.t - pad.b) * (1 - (y - lo) / (hi - lo));
		let s = `<svg viewBox="0 0 ${W} ${H}" role="img" aria-label="${esc(title)}">`;
		const ticks = log ? Array.from({ length: Math.floor(hi) - Math.ceil(lo) + 1 }, (_, i) => Math.ceil(lo) + i) : nice(lo, hi, 4);
		const tickLabel = (v: number) => (!log ? fmt(v) : v === floor ? 'exact 0' : v >= 0 ? String(10 ** v) : '1e' + v);
		ticks.forEach((v) => {
			s += `<line x1="${pad.l}" x2="${W - pad.r}" y1="${Y(v)}" y2="${Y(v)}" stroke="var(--rule)" stroke-width="1" ${log && v === floor ? 'stroke-dasharray="3 3"' : ''}/><text x="${pad.l - 8}" y="${Y(v) + 4}" text-anchor="end" font-family="var(--mono)" font-size="12" fill="var(--muted)">${tickLabel(v)}</text>`;
		});
		nice(0, tspan, W < 600 ? 4 : 6).forEach((v) => {
			if (v <= tspan + 1e-9) s += `<text x="${X(v)}" y="${H - 8}" text-anchor="middle" font-family="var(--mono)" font-size="12" fill="var(--muted)">${fmt(v)} s</text>`;
		});
		lines.forEach((L) => {
			let d = '', pen = false;
			L.d.forEach((y, i) => {
				if (y === null || !isFinite(y)) { pen = false; return; }
				d += (pen ? 'L' : 'M') + X(i / L.fps).toFixed(1) + ',' + Y(y).toFixed(1);
				pen = true;
			});
			s += `<path d="${d}" fill="none" stroke="${L.c}" stroke-width="2" ${L.dash ? 'stroke-dasharray="6 4"' : ''} stroke-linejoin="round"/>`;
		});
		s += `<line class="playhead" data-t="${tspan}" data-x0="${pad.l}" data-w="${W - pad.l - pad.r}" x1="${pad.l}" x2="${pad.l}" y1="${pad.t}" y2="${H - pad.b}" stroke="var(--hot-fill)" stroke-width="1.5"/></svg>`;
		return s;
	}
	function chartBlock(M: Chart) {
		const vis = variants.filter((V) => !V.v.ghost && (!M.scene || V.v.scene === M.scene));
		const rowsOf = variants.filter((V) => (!V.v.ghost || doc.variants.some((x) => x.ghost)) && (!M.scene || V.v.scene === M.scene));
		const multi = M.multi && M.multi.length > 1;
		let html = '';
		if (multi) {
			const kc = VCOL();
			html = vis
				.map((V) => `<div>${vis.length > 1 ? `<div class="ct">${esc(V.v.label)}</div>` : ''}${chartSVG(V.v.label, M.multi!.map((k, j) => ({ d: series(V.v, k), c: kc[j % 4], fps: V.v.fps, dash: k === 'chain_weight' })), vis.length > 1)}</div>`)
				.join('');
			html += `<div class="legend">${M.multi!.map((k, j) => `<span><i style="background:${kc[j % 4]}"></i>${esc(k)}</span>`).join('')}</div>`;
		} else {
			html = `<div>${chartSVG(M.label, vis.map((V) => ({ d: series(V.v, M.key!), c: V.col, fps: V.v.fps })), false, M.log)}</div>`;
		}
		if (M.alt) {
			html += `<div><div class="ct">${esc(M.alt.label)}${M.alt.unit ? ' [' + esc(M.alt.unit) + ']' : ''}</div>${chartSVG(M.alt.label, vis.map((V) => ({ d: series(V.v, M.alt!.key), c: V.col, fps: V.v.fps })), true)}</div>`;
		}
		const keys = M.multi || [M.key!];
		const head = `<tr><th>Variant</th>${keys.map((k) => `<th>final ${esc(M.multi ? k : M.label)}${M.unit ? ' [' + esc(M.unit) + ']' : ''}</th>`).join('')}${keys.length === 1 ? '<th>min … max</th>' : ''}</tr>`;
		const rows = rowsOf.map((V) => {
			const v = V.v;
			const fin = v.metric[v.metric.length - 1] || {};
			let cells = keys.map((k) => `<td class="num">${fmt3(fin[k])}</td>`).join('');
			if (keys.length === 1) {
				const sr = series(v, keys[0]).filter((x): x is number => x !== null);
				cells += `<td class="num">${fmt3(Math.min(...sr))} … ${fmt3(Math.max(...sr))}</td>`;
			}
			return `<tr><td><i style="background:${V.col}"></i>${esc(v.label)}</td>${cells}</tr>`;
		});
		return (
			`<div class="chartblock"><div class="charth"><span>${esc(M.label)}</span><span>${M.unit ? '[' + esc(M.unit) + ']' : ''}</span></div>` +
			`<div class="charts${multi && vis.length > 1 ? ' multi' : ''}">${html}</div>` +
			`<div class="tbl"><table><thead>${head}</thead><tbody>${rows.join('')}</tbody></table></div></div>`
		);
	}
	function drawCharts() {
		const M = doc.metric;
		const specs = M ? M.charts || [M] : [];
		chartwrap.hidden = !specs.length;
		chartwrap.innerHTML = specs.map(chartBlock).join('');
		setPose(t);
	}

	// ---------- controls
	const setPlaying = (p: boolean) => {
		playing = p;
		playBtn.textContent = p ? 'Pause' : t >= T - 1e-6 ? 'Replay' : 'Play';
	};
	playBtn.addEventListener('click', () => {
		if (!playing && t >= T - 1e-6) t = 0;
		setPlaying(!playing);
	});
	scrub.addEventListener('input', () => {
		setPlaying(false);
		t = (T * +scrub.value) / 1000;
		setPose(t);
		snapFollow();
	});
	const speedGroup = q('.speed');
	const setSpeed = (s: number) => {
		speed = s;
		speedGroup.querySelectorAll<HTMLButtonElement>('button').forEach((b) => {
			b.classList.toggle('on', +b.dataset.s! === s);
			b.setAttribute('aria-pressed', String(+b.dataset.s! === s));
		});
	};
	speedGroup.addEventListener('click', (e) => {
		const b = (e.target as HTMLElement).closest('button');
		if (b) setSpeed(+b.dataset.s!);
	});
	q('.recenter').addEventListener('click', () => {
		world.updateMatrixWorld(true);
		fitCamera();
	});

	const resize = () => {
		const w = stage.clientWidth, h = stage.clientHeight;
		if (!w || !h) return;
		renderer.setSize(w, h, false);
		panes.forEach((P) => {
			P.camera.aspect = P.el.clientWidth / Math.max(1, P.el.clientHeight);
			P.camera.updateProjectionMatrix();
		});
	};
	new ResizeObserver(resize).observe(stage);
	// Jumps in time move a follow camera at once instead of gliding.
	function snapFollow() {
		world.updateMatrixWorld(true);
		panes.forEach((P) => {
			if (!P.view.follow || !P.smoothed) return;
			const p = followPoint(P);
			if (!p) return;
			P.camera.position.add(p.clone().sub(P.smoothed));
			P.smoothed.copy(p);
			P.controls.target.copy(p);
		});
	}
	let chartWidth = chartwrap.clientWidth;
	new ResizeObserver(() => {
		if (Math.abs(chartwrap.clientWidth - chartWidth) > 24) {
			chartWidth = chartwrap.clientWidth;
			drawCharts();
		}
	}).observe(chartwrap);
	// Render only while the stage is on screen; the clock holds at 0 until the stage is first seen.
	let visible = false, seen = false;
	new IntersectionObserver((entries) => {
		visible = entries[0].isIntersecting;
		if (visible && !seen) {
			seen = true;
			restart();
		}
	}).observe(stage);
	function restart() {
		t = 0;
		last = performance.now();
		setPose(0);
		snapFollow();
		setPlaying(true);
	}
	// A page restored from the back/forward cache plays again from the start.
	window.addEventListener('pageshow', (e) => e.persisted && restart());
	document.addEventListener('visibilitychange', () => (last = performance.now()));

	resize();
	build(false);
	setSpeed(speed);
	setPlaying(true);
	onThemeChange(() => build(true));

	function tick(now: number) {
		const dt = Math.max(0, Math.min(0.1, (now - last) / 1000));
		last = now;
		if (playing && seen) {
			t = Math.min(T, t + dt * speed);
			if (t >= T) setPlaying(false);
			setPose(t);
		}
		if (visible) {
			world.updateMatrixWorld(true);
			const sw = stage.getBoundingClientRect();
			renderer.shadowMap.needsUpdate = true;
			panes.forEach((P) => {
				if (P.view.follow && P.smoothed) {
					const p = followPoint(P);
					if (p) {
						// Exponential smoothing in wall time, so the camera settles while paused.
						const a = 1 - Math.exp(-dt / (P.view.follow.smooth ?? 0.25));
						const step = p.sub(P.smoothed).multiplyScalar(a);
						P.smoothed.add(step);
						P.camera.position.add(step);
						P.controls.target.copy(P.smoothed);
					}
				}
				P.controls.update();
				const r = P.el.getBoundingClientRect();
				const x = r.left - sw.left, y = sw.bottom - r.bottom;
				renderer.setViewport(x, y, r.width, r.height);
				renderer.setScissor(x, y, r.width, r.height);
				renderer.render(scene, P.camera);
			});
			if (overview) placeLabels();
		}
		requestAnimationFrame(tick);
	}
	requestAnimationFrame(tick);
}
