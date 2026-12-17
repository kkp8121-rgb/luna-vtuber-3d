# 1:1 Multi-View Reference & Clay-Guided Overpainting Prompt Templates

다른 캐릭터를 동일한 V4 상업 품질로 재현할 때 그대로 복사·치환해서 사용하는 검증 완료 프롬프트 세트입니다.

> **핵심 운용 원칙**
> 1. 7-뷰 오버페인팅은 **반드시 1개씩 순차 실행**한다 (`face` → `front_l45` → `front_r45` → `back` → `front` → `left` → `right`).
> 2. 앞서 생성 완료된 이미지(`painted_face`, `painted_front_l45` 등)를 **스타일·팔레트 앵커 레퍼런스**로 계속 함께 첨부한다.
> 3. 배경은 항상 클레이 가이드와 동일한 균일 단색 **`#B4B6BA`**를 유지하고, 어떤 스파클·텍스트·바닥 그림자도 넣지 않는다.

---

## Phase A. 4-View A-Pose 턴어라운드 준비 (3D 메쉬 생성용)

### A-1. 좌/우 측면 정사영 턴어라운드 (`side_turnaround.jpg`)
- **첨부:** 원본 2D 컨셉 시트 (`concept_sheet.jpg`)
```text
Create a clean 2-panel orthographic SIDE PROFILE character turnaround sheet of <CHARACTER_NAME> strictly matching the attached 2D concept sheet.
- Layout: 2 side-by-side full-body panels on pure flat uniform light-gray background (#E8EAEF):
  - LEFT panel: Character's LEFT side profile (character facing LEFT in the image), neutral relaxed standing A-pose, arms straight down at sides, feet flat.
  - RIGHT panel: Character's RIGHT side profile (character facing RIGHT in the image), exact symmetric height and alignment.
- Preserve EVERY exact detail from the concept sheet: hairstyle, accessories, side-specific pins/straps, jacket pockets, skirt layers, socks, shoes, and exact color palette.
- Clean flat anime cel-shading illustration, crisp dark linework, NO text, NO labels, NO floating mascots, NO sparkles, NO floor shadow.
```

### A-2. 정면 대칭 A-Pose (`front_apose.jpg`)
- **첨부:** 원본 2D 컨셉 시트 (`concept_sheet.jpg`)
```text
Create a single centered orthographic FRONT VIEW full-body illustration of <CHARACTER_NAME> in a clean symmetric standing A-pose, strictly matching the attached concept sheet's exact proportions, face, outfit, and back-view A-pose limb angles.
- Pose: Straight-on symmetric front view, head upright, both arms angled downward ~35 degrees in relaxed A-pose with open fingers, legs straight and slightly apart, feet flat on the ground.
- Preserve 100% of the exact face, eye gradient, hair strands, accessories, outfit folds, and colors from the concept sheet.
- Pure uniform light-gray background (#E8EAEF), NO floating mascots, NO sparkles, NO text, NO floor shadow.
```

---

## Phase B. 7-View 1:1 클레이 가이드 오버페인팅 (4K 텍스처 베이킹용)

> 각 프롬프트 실행 전 `work/paint_guides/guide_{view}.png`가 준비되어 있어야 합니다.

### B-1. `painted_face` (가장 먼저 생성 — 전체 팔레트/얼굴 앵커!)
- **첨부:** `work/paint_guides/guide_face.png`, 원본 컨셉 시트, 정면 A-Pose 레퍼런스
```text
Paint a 1:1 GEOMETRY-ALIGNED anime color illustration directly ON TOP OF the attached Blender 3D clay close-up guide (`guide_face.png`), faithfully matching <CHARACTER_NAME> from the concept sheet.

CRITICAL ALIGNMENT RULES (TEXTURE PROJECTION MAP — PIXEL-EXACT!):
1. Keep the EXACT silhouette, framing, head size, bang tips, headgear/accessories, chin, neck, and shoulders of `guide_face.png` 100% PIXEL-IDENTICAL! Do NOT zoom, crop, tilt, shift, or change ANY contour!
2. Paint ONLY flat, bright, clean Japanese anime VTuber cel-shading colors (NO heavy dark cast shadows, NO dramatic rim lighting, NO gray clay shading left over — pure clean vibrant albedo colors suitable for 3D UV projection!):
   - Skin: luminous porcelain anime skin with soft cheek blush, tiny delicate nose shadow dot, and cute gentle smile matching the concept sheet.
   - Eyes: HUGE, ultra-crisp, luminous anime eyes matching the concept sheet's exact iris gradient, dark upper lash line, crisp white specular highlights, and catchlights.
   - Hair & Accessories: exact hair color/shading and accessories aligned directly onto every sculpted bang lock and accessory in `guide_face.png`.
   - Background: 100% uniform flat solid gray (#B4B6BA) matching `guide_face.png` outside the silhouette — NO sparkles, NO text, NO borders!
```

### B-2. `painted_front_l45` (Front 3/4 — 캐릭터가 오른쪽을 향함)
- **첨부:** `work/paint_guides/guide_front_l45.png`, 원본 컨셉 시트, 측면 턴어라운드, `painted_face`
```text
Paint a 1:1 PIXEL-EXACT GEOMETRY-ALIGNED full-body Front-3/4 (facing viewer's right) anime color texture directly ON TOP OF the attached Blender 3D clay 3/4 guide (`guide_front_l45.png`), matching <CHARACTER_NAME>'s exact colors, linework, and outfit from the concept sheet and `painted_face`.

CRITICAL 3D TEXTURE PROJECTION RULES:
1. Keep the EXACT 100% PIXEL-IDENTICAL silhouette, framing, 3/4 head angle, hair sweep, arms, hands, outfit hem, accessories, legs, and boots of `guide_front_l45.png`! ZERO pose/contour drift!
2. Clean, bright, flat-lit Japanese anime VTuber cel-shading albedo matching `painted_face` (NO gray clay shading left over, NO heavy dark cast shadows).
3. Respect side-specific asymmetric details accurately (only draw accessories that belong on the character's RIGHT side).
4. Background: 100% uniform flat solid gray (#B4B6BA) outside silhouette — NO sparkles, NO text, NO shadow!
```

### B-3. `painted_front_r45` (Front 3/4 — 캐릭터가 왼쪽을 향함)
- **첨부:** `work/paint_guides/guide_front_r45.png`, 원본 컨셉 시트, `painted_front_l45`, `painted_face`
```text
Paint a 1:1 PIXEL-EXACT GEOMETRY-ALIGNED full-body Front-3/4 (facing viewer's left) anime color texture directly ON TOP OF `guide_front_r45.png`, matching the EXACT colors, linework, and shading of `painted_front_l45` and `painted_face`.
- 100% PIXEL-IDENTICAL silhouette & pose to `guide_front_r45.png` (ZERO drift!).
- Include all left-side asymmetric accessories (e.g., left-bang hairpin, left-hip strap) aligned directly onto their sculpted 3D counterparts in `guide_front_r45.png`.
- Clean flat-lit anime cel albedo on uniform flat gray (#B4B6BA) background — NO sparkles, NO text, NO shadow!
```

### B-4. `painted_back` (후면)
- **첨부:** `work/paint_guides/guide_back.png`, 원본 컨셉 시트(후면 뷰), `painted_front_r45`
```text
Paint a 1:1 PIXEL-EXACT GEOMETRY-ALIGNED full-body BACK anime color texture directly ON TOP OF `guide_back.png`, matching the concept sheet's back view and the EXACT palette/linework of `painted_front_r45`.
- 100% PIXEL-IDENTICAL silhouette, back hair/twin-tails, back collar/hood, cuffs, skirt back, charms, legs, and boots to `guide_back.png`!
- Clean flat-lit anime cel albedo (NO gray clay left over, NO heavy cast shadows) on uniform flat gray (#B4B6BA) background — NO sparkles, NO text, NO floor shadow!
```

### B-5. `painted_front` (정면)
- **첨부:** `work/paint_guides/guide_front.png`, `painted_face`, `painted_front_l45`, `painted_back`
```text
Paint a 1:1 PIXEL-EXACT GEOMETRY-ALIGNED full-body FRONT anime color texture directly ON TOP OF `guide_front.png`, matching the EXACT face of `painted_face` and the EXACT outfit palette/linework of `painted_front_l45` and `painted_back`.
- 100% PIXEL-IDENTICAL silhouette, framing, hair curls, hands, skirt hem, dangling charms, legs, and boots to `guide_front.png`!
- Clean flat-lit anime cel albedo on uniform flat gray (#B4B6BA) background — NO sparkles, NO text, NO floor shadow!
```

### B-6. `painted_left` (카메라 `-X` → 캐릭터의 오른쪽 측면, 이미지에서 오른쪽 바라봄!)
- **첨부:** `work/paint_guides/guide_left.png`, `painted_front`, `painted_front_l45`, 측면 턴어라운드
```text
Paint a 1:1 PIXEL-EXACT GEOMETRY-ALIGNED full-body SIDE PROFILE (facing viewer's RIGHT — showing the character's RIGHT side!) anime color texture directly ON TOP OF `guide_left.png`, matching the EXACT palette/linework of `painted_front` and `painted_front_l45`.
- 100% PIXEL-IDENTICAL silhouette to `guide_left.png`!
- Include ONLY right-side asymmetric details; clean flat-lit anime cel albedo on uniform flat gray (#B4B6BA) background — NO sparkles, NO text, NO shadow!
```

### B-7. `painted_right` (카메라 `+X` → 캐릭터의 왼쪽 측면, 이미지에서 왼쪽 바라봄!)
- **첨부:** `work/paint_guides/guide_right.png`, `painted_front`, `painted_front_r45`, `painted_left`
```text
Paint a 1:1 PIXEL-EXACT GEOMETRY-ALIGNED full-body SIDE PROFILE (facing viewer's LEFT — showing the character's LEFT side!) anime color texture directly ON TOP OF `guide_right.png`, matching the EXACT palette/linework of `painted_left` and `painted_front_r45`.
- 100% PIXEL-IDENTICAL silhouette to `guide_right.png`!
- Include all left-side asymmetric details (hairpin, hip strap, etc.) aligned directly onto `guide_right.png`.
- Clean flat-lit anime cel albedo on uniform flat gray (#B4B6BA) background — NO sparkles, NO text, NO shadow!
```
