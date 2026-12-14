// ADE20K (150 classes) → Kanso semantic buckets + map synthesis (M5).
//
// Class names below are transcribed in output-index order from the HF
// repo `config.json` `id2label` of Xenova/segformer-b0-finetuned-ade-512-512
// (fetched and diffed at Milestone 5 implementation time — index order is
// load-bearing). Bucket assignment is by explicit class sets with
// `background` as the safe default (smooth/flat guidance can never destroy
// detail the way a wrong "hero" assignment could).

import { BUCKET_INFO, type SceneChip, type SemanticBucket } from '../lib/types';

/** ADE20K class names in model output-index order (length 150). */
export const ADE20K_CLASSES: readonly string[] = [
  'wall', // 0
  'building', // 1
  'sky', // 2
  'floor', // 3
  'tree', // 4
  'ceiling', // 5
  'road', // 6
  'bed', // 7
  'windowpane', // 8
  'grass', // 9
  'cabinet', // 10
  'sidewalk', // 11
  'person', // 12
  'earth', // 13
  'door', // 14
  'table', // 15
  'mountain', // 16
  'plant', // 17
  'curtain', // 18
  'chair', // 19
  'car', // 20
  'water', // 21
  'painting', // 22
  'sofa', // 23
  'shelf', // 24
  'house', // 25
  'sea', // 26
  'mirror', // 27
  'rug', // 28
  'field', // 29
  'armchair', // 30
  'seat', // 31
  'fence', // 32
  'desk', // 33
  'rock', // 34
  'wardrobe', // 35
  'lamp', // 36
  'bathtub', // 37
  'railing', // 38
  'cushion', // 39
  'base', // 40
  'box', // 41
  'column', // 42
  'signboard', // 43
  'chest of drawers', // 44
  'counter', // 45
  'sand', // 46
  'sink', // 47
  'skyscraper', // 48
  'fireplace', // 49
  'refrigerator', // 50
  'grandstand', // 51
  'path', // 52
  'stairs', // 53
  'runway', // 54
  'case', // 55
  'pool table', // 56
  'pillow', // 57
  'screen door', // 58
  'stairway', // 59
  'river', // 60
  'bridge', // 61
  'bookcase', // 62
  'blind', // 63
  'coffee table', // 64
  'toilet', // 65
  'flower', // 66
  'book', // 67
  'hill', // 68
  'bench', // 69
  'countertop', // 70
  'stove', // 71
  'palm', // 72
  'kitchen island', // 73
  'computer', // 74
  'swivel chair', // 75
  'boat', // 76
  'bar', // 77
  'arcade machine', // 78
  'hovel', // 79
  'bus', // 80
  'towel', // 81
  'light', // 82
  'truck', // 83
  'tower', // 84
  'chandelier', // 85
  'awning', // 86
  'streetlight', // 87
  'booth', // 88
  'television receiver', // 89
  'airplane', // 90
  'dirt track', // 91
  'apparel', // 92
  'pole', // 93
  'land', // 94
  'bannister', // 95
  'escalator', // 96
  'ottoman', // 97
  'bottle', // 98
  'buffet', // 99
  'poster', // 100
  'stage', // 101
  'van', // 102
  'ship', // 103
  'fountain', // 104
  'conveyer belt', // 105
  'canopy', // 106
  'washer', // 107
  'plaything', // 108
  'swimming pool', // 109
  'stool', // 110
  'barrel', // 111
  'basket', // 112
  'waterfall', // 113
  'tent', // 114
  'bag', // 115
  'minibike', // 116
  'cradle', // 117
  'oven', // 118
  'ball', // 119
  'food', // 120
  'step', // 121
  'tank', // 122
  'trade name', // 123
  'microwave', // 124
  'pot', // 125
  'animal', // 126
  'bicycle', // 127
  'lake', // 128
  'dishwasher', // 129
  'screen', // 130
  'blanket', // 131
  'sculpture', // 132
  'hood', // 133
  'sconce', // 134
  'vase', // 135
  'traffic light', // 136
  'tray', // 137
  'ashcan', // 138
  'fan', // 139
  'pier', // 140
  'crt screen', // 141
  'plate', // 142
  'monitor', // 143
  'bulletin board', // 144
  'shower', // 145
  'radiator', // 146
  'glass', // 147
  'clock', // 148
  'flag', // 149
];

/** Hero/Subject indices: keep every internal detail (flatten 0.08). */
const HERO = new Set([
  7, // bed
  12, // person
  15, // table
  19, // chair
  20, // car
  23, // sofa
  30, // armchair
  31, // seat
  33, // desk
  36, // lamp
  43, // signboard
  56, // pool table
  64, // coffee table
  67, // book
  69, // bench
  74, // computer
  75, // swivel chair
  76, // boat
  78, // arcade machine
  80, // bus
  82, // light
  83, // truck
  85, // chandelier
  87, // streetlight
  89, // television receiver
  90, // airplane
  92, // apparel
  98, // bottle
  102, // van
  103, // ship
  108, // plaything
  110, // stool
  115, // bag
  116, // minibike
  119, // ball
  120, // food
  126, // animal
  127, // bicycle
  130, // screen
  132, // sculpture
  134, // sconce
  135, // vase
  136, // traffic light
  139, // fan
  141, // crt screen
  142, // plate
  143, // monitor
  144, // bulletin board
  147, // glass
  148, // clock
  149, // flag
]);

/** Foliage/Nature indices: clump busy texture into sculpted blocks. */
const FOLIAGE = new Set([
  4, // tree
  9, // grass
  13, // earth
  16, // mountain
  17, // plant
  21, // water
  26, // sea
  29, // field
  34, // rock
  46, // sand
  60, // river
  66, // flower
  68, // hill
  72, // palm
  91, // dirt track
  94, // land
  104, // fountain
  109, // swimming pool
  113, // waterfall
  128, // lake
]);

/** Architecture/Hard-geometry indices: moderate clumping, strong edges. */
const ARCHITECTURE = new Set([
  1, // building
  8, // windowpane
  14, // door
  25, // house
  32, // fence
  38, // railing
  42, // column
  45, // counter
  48, // skyscraper
  51, // grandstand
  53, // stairs
  58, // screen door
  59, // stairway
  61, // bridge
  73, // kitchen island
  77, // bar
  79, // hovel
  84, // tower
  86, // awning
  88, // booth
  93, // pole
  95, // bannister
  96, // escalator
  99, // buffet
  101, // stage
  105, // conveyer belt
  114, // tent
  121, // step
  140, // pier
]);

/** Per-class bucket table (length 150; default `background`). */
export const BUCKET_TABLE: readonly SemanticBucket[] = (() => {
  const table: SemanticBucket[] = new Array(ADE20K_CLASSES.length).fill('background');
  for (const i of HERO) table[i] = 'hero';
  for (const i of FOLIAGE) table[i] = 'foliage';
  for (const i of ARCHITECTURE) table[i] = 'architecture';
  return table;
})();

export function bucketForClass(classIdx: number): SemanticBucket {
  return BUCKET_TABLE[classIdx] ?? 'background';
}

/** Display name for a class index (falls back to a generic label). */
export function classLabel(classIdx: number): string {
  const name = ADE20K_CLASSES[classIdx];
  if (!name) return `class ${classIdx}`;
  // Title-case the first letter for chips ("tree" → "Tree").
  return name.charAt(0).toUpperCase() + name.slice(1);
}

export interface SemanticMaps {
  edge: Float32Array;
  importance: Float32Array;
  flatten: Float32Array;
  /** Bucket-colour overlay, RGBA bytes (length w*h*4). */
  overlayRgba: Uint8ClampedArray;
  chips: SceneChip[];
  outW: number;
  outH: number;
}

/**
 * Synthesize the three Kanso maps + overlay + scene chips from a label map.
 *
 * - `edgeMap`: 1.0 where 4-neighbours are different buckets (silhouette,
 *   e.g. tree vs sky), 0.65 where the bucket matches but the class differs
 *   (e.g. tree vs grass). Stamped on both pixels of each boundary pair so
 *   boundaries are 2px wide at 128² — the core's `(1 − 0.85·flatten)`
 *   floor + its own edge carving restore razor sharpness.
 * - `flattenMap`: bucket flatten **carved down along edges**
 *   (`flatten × (1 − edge)`) so outer shapes stay sharp while noisy
 *   interiors (leaves) clump cleanly.
 * - `importanceMap`: bucket importance, boosted along edges.
 * - Chips: classes covering ≥1.5% of the image, sorted desc, top 6.
 */
export function synthesizeMaps(
  labels: Int32Array,
  outW: number,
  outH: number,
): SemanticMaps {
  const n = outW * outH;
  const edge = new Float32Array(n);
  const importance = new Float32Array(n);
  const flatten = new Float32Array(n);
  const overlayRgba = new Uint8ClampedArray(n * 4);
  const counts = new Int32Array(ADE20K_CLASSES.length);

  for (let p = 0; p < n; p++) {
    const cls = labels[p] ?? 0;
    counts[cls] = (counts[cls] ?? 0) + 1;
    const bucket = bucketForClass(cls);
    const info = BUCKET_INFO[bucket];
    const [r, g, b] = info.rgb;
    overlayRgba[p * 4] = r;
    overlayRgba[p * 4 + 1] = g;
    overlayRgba[p * 4 + 2] = b;
    overlayRgba[p * 4 + 3] = 255;
    importance[p] = info.importance;
    flatten[p] = info.flatten;
  }

  const stampEdge = (a: number, b: number, value: number) => {
    if (value > edge[a]) edge[a] = value;
    if (value > edge[b]) edge[b] = value;
  };
  for (let y = 0; y < outH; y++) {
    for (let x = 0; x < outW; x++) {
      const p = y * outW + x;
      const clsP = labels[p] ?? 0;
      const bucketP = bucketForClass(clsP);
      const neighbours: number[] = [];
      if (x + 1 < outW) neighbours.push(p + 1);
      if (y + 1 < outH) neighbours.push(p + outW);
      for (const q of neighbours) {
        const clsQ = labels[q] ?? 0;
        if (clsQ === clsP) continue;
        const value = bucketForClass(clsQ) !== bucketP ? 1.0 : 0.65;
        stampEdge(p, q, value);
      }
    }
  }

  for (let p = 0; p < n; p++) {
    flatten[p] *= 1.0 - edge[p];
    importance[p] = Math.min(1.0, importance[p] + 0.15 * edge[p]);
  }

  const chips: SceneChip[] = [];
  for (let c = 0; c < ADE20K_CLASSES.length; c++) {
    const coverage = counts[c] / n;
    if (coverage >= 0.015) {
      chips.push({ label: classLabel(c), bucket: bucketForClass(c), coverage });
    }
  }
  chips.sort((a, b) => b.coverage - a.coverage);

  return { edge, importance, flatten, overlayRgba, chips: chips.slice(0, 6), outW, outH };
}
