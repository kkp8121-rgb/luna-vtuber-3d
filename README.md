# Luna (루나) — 3D VTuber Studio Showcase (V6 Hybrid AAA Props + Modular VRM + VRMA Mocap)

> **NEW — V6 Studio Hybrid Architecture (Modular Clean-Topology VRM + 384³ Neural Sculpted Hero Props + SubD Wrinkled Cloth + Cycles AO + Diffeomorphic Face Sculpt):**
> **CC0 1.0 Quad Anime Base (`Sendagaya_Shino.vrm`, 42 Real Facial Blendshapes + 30 Finger Bones) + Diffeomorphic Luna Anime Face Morph (0% Blink Gap) + 384³ `Hunyuan3D-2mini` Sculpted Platform Sneakers & Cat-Ear Gaming Headphones (2K Multi-View OptiX Baked + Cyan LED Emission) + SubD Gravity-Draped Bomber Jacket & Open-Loop Satin Bow (2K UV Atlas + Cycles OptiX AO) + `SHRINKWRAP` Zero-Clipping Cyber Belt + 10-Ribbon Flowing S-Curve Twin-Tails + Real Human `.vrma` Mocap + 24-Bone 3D Verlet Spring Physics**

## V6 최종 쇼케이스 — V5의 무결점 리깅·표정·모캡 위에 V4급 스컬프팅 디테일 결합

V5에서 해결한 **측면 가면 0% · 다리 안쪽 결함 0% · 겨드랑이 구멍 0% · 실제 42종 표정/윙크/립싱크 · 30 손가락 본 · 실제 `.vrma` 모션캡처** 구조는 100% 유지하면서, V5의 아쉬움이었던 원통 조합 프롭·단색 파이프 소매·바나나 트윈테일·벨트 Z-fighting을 전면 재설계해 상업 게임/홀로라이브 급으로 끌어올린 완성판입니다.

| V6 8.0s VTuber Idol Showcase (240f @ 30fps, Mocap + Face + Physics) | V6 6.0s 360° Live Animated Turnaround (180f @ 30fps) |
| :---: | :---: |
| ![V6 Showcase GIF](renders/luna_v6_vtuber_showcase.gif) | ![V6 Turntable GIF](renders/luna_v6_turntable_360.gif) |
| [V6 MP4 원본 (1024×1024, 3.21 MB)](renders/luna_v6_vtuber_showcase.mp4) | [V6 MP4 원본 (1024×1024, 2.31 MB)](renders/luna_v6_turntable_360.mp4) |

![V6 Ruthless 8-Panel Motion Audit](renders/00_v6_ruthless_8panel_audit.png)

### V6 히어로 프롭(384³ 독립 스컬프트 + 2K OptiX 멀티뷰 베이킹) & 90° 측면 1024p 무결점 검증

| 384³ Platform Sneaker (2K + LED) | 384³ Cat-Ear Headphones (2K + LED) | V6 90° Left Profile (Live Motion) | V6 90° Right Profile (Live Motion) |
| :---: | :---: | :---: | :---: |
| ![Boot](renders/v6_hero_boot_preview.png) | ![Headphones](renders/v6_hero_headphones_preview.png) | ![SideL](renders/v6_frame_side90_left.png) | ![SideR](renders/v6_frame_side90_right.png) |

- **384³ 독립 뉴럴 히어로 프롭 (`v6_gen_hero_props.py`, `v6_prep_and_bake_props.py`):** 로컬 `Hunyuan3D-2mini` FP16(4GB VRAM)으로 스니커즈와 고양이귀 헤드폰을 개별 384³ 스컬프트 → `xatlas` UV-심 보존 부유 조각 제거 + 용접 외향 법선 보정(`fix_split_uv_island_normals`) + 외곽 flood-fill 3D 정점 정합 + 3D KDTree 무결점 보간으로 2K 알베도·AO·시안 LED 에미시브 베이킹 완료(**검은 패치 0.000%**).
- **미분동형(Diffeomorphic) 루나 얼굴 비율 스컬프트 (`v6_build_luna.py`):** 연속 3D 가우시안 변환을 `Basis`와 41개 상대 표정 셰이프키 전체에 동일 적용해 눈 크기(+13%Z/+7.5%X)·둥근 볼·갸름한 턱으로 비율을 끌어올리면서도 **`Blink=1.0` 눈꺼풀 틈새 0.000%** 보장!
- **SubD 중력 드레이프 보머 재킷 & Open-Loop 사틴 리본 + Cycles OptiX AO:** 소매 하단 중력 처짐·팔꿈치/손목 개더 주름·3D 카고 암포켓·속이 빈 접힌 사틴 세일러 리본 + 베벨 초승달 브로치 위에 2K 일러스트 UV 아틀라스(지퍼 이빨·립 니트·골드 스냅버튼) + 실제 Cycles OptiX AO를 합성.
- **`SHRINKWRAP` 0%-클리핑 사이버 벨트 & 후방 S-커브 10-리본 실키 트윈테일:** 플리츠 스커트에 `SHRINKWRAP(OUTSIDE_SURFACE)` + 외향 `SOLIDIFY` + 스커트 웨이트 전사로 360° Z-fighting 0% 달성, 등 뒤로 우아하게 흐르는 10-리본 S-커브 트윈테일 + 하완 콜라이더로 소매 간섭 0% 달성.
- **V6 프로덕션 에셋:** [`assets/luna_vtuber_v6_rigged.blend`](assets/luna_vtuber_v6_rigged.blend) (16.93 MB) · [`assets/luna_vtuber_v6_rigged.glb`](assets/luna_vtuber_v6_rigged.glb) (10.89 MB, 162본 + 42 모프 타깃 + 384³ 프롭 + 8초 애니메이션 베이크) · [`renders/01_v6_static_8panel_audit.png`](renders/01_v6_static_8panel_audit.png)

---

## V5 아카이브 — 모듈형 클린 토폴로지 + 실제 모션캡처 + 표정·윙크·립싱크 + 스프링본 물리

단일 메시 뉴럴 SDF(V4)가 가진 근본적 한계(**90° 측면 얼굴 가면 현상, 다리 안쪽 Voronoi 회색 줄무늬·별 참 융합, 팔 거상 시 겨드랑이 경계, 표정/손가락 부재**)를 완전히 돌파하기 위해, **파츠별 완전 분리 모듈형 VRM + 실제 모션캡처(`.vrma`) 아키텍처**로 처음부터 전면 재설계한 첫 마일스톤입니다.

| V5 8.0s VTuber Idol Showcase (240f @ 30fps, Mocap + Face + Physics) | V5 6.0s 360° Live Animated Turnaround (180f @ 30fps) |
| :---: | :---: |
| ![V5 Showcase GIF](renders/luna_v5_vtuber_showcase.gif) | ![V5 Turntable GIF](renders/luna_v5_turntable_360.gif) |
| [V5 MP4 원본 (1024×1024, 2.76 MB)](renders/luna_v5_vtuber_showcase.mp4) | [V5 MP4 원본 (1024×1024, 1.82 MB)](renders/luna_v5_turntable_360.mp4) |

![V5 Ruthless 8-Panel Audit](renders/00_v5_ruthless_8panel_audit.png)

- **측면 가면 현상 0% & 진짜 3D 표정:** CC0 쿼드 애니메 헤드·독립 3D 안구/속눈썹/입 + 뺨과 떨어져 떠 있는 레이어드 은발→라벤더 헤어 + 실제 42종 VRM 셰이프키(`Blink`, `Blink_L` 윙크, `Joy`, `Fun`, `Surprised`, `A/I/U/E/O` 립싱크) + 안구 본 시선 트래킹(`J_Adj_L/R_FaceEye`)
- **다리 안쪽 & 의상 경계 결함 0%:** 100% 분리된 양다리 UV에 직접 2K 시안 스트라이프 니삭스 채색(Voronoi 블리드 0%), T-Pose에서 바디 웨이트를 `DATA_TRANSFER`로 정밀 전사한 오프숄더 보머 재킷 + 내부 팔 피부 컬링(겨드랑이 구멍·팔꿈치 돌출 0%), 허공에 독립 매달려 흔들리는 3D 골드 별 참(허벅지 융합 0%)
- **실제 휴먼 모션캡처 + 3D 물리 시뮬레이션:** MIT `.vrma` 3종(`Goodbye` 환영 웨이브 → `Jump` 공중 점프 → `LookAround` 고개 돌림 & 아이돌 힙 틸트) 월드-델타 쿼터니언 SLERP 심리스 블렌딩 + 24개 스프링본(트윈테일 2×6, 옆머리 2×2, 플리츠 스커트 6, 별 참 2) 3D Verlet 물리 + 바디/다리 충돌 회피
- **초경량 프로덕션 에셋:** [`assets/luna_vtuber_v5_rigged.blend`](assets/luna_vtuber_v5_rigged.blend) (6.61 MB) · [`assets/luna_vtuber_v5_rigged.glb`](assets/luna_vtuber_v5_rigged.glb) (6.33 MB, 162본 + 42 모프 타깃 + 8초 애니메이션 베이크)

---

## V4 아카이브 — 4-View `Hunyuan3D-2mv` + 7-View 1:1 Clay Overpainting + OptiX 4K Baking

![Luna V4 Master Showcase](renders/00_luna_v4_master_showcase.png)

## 풀 리깅 & 6초 심리스 버튜버 애니메이션 (39-Bone Humanoid + 2-Bone IK + Twin-Tail Physics)

| Idol Greeting Loop (180f @ 30fps) | 360° Animated Turnaround (180f @ 30fps) |
| :---: | :---: |
| ![Greeting GIF](renders/luna_v4_vtuber_greeting.gif) | ![Turntable GIF](renders/luna_v4_turntable_360.gif) |
| [MP4 원본 (1024×1024, 2.18 MB)](renders/luna_v4_vtuber_greeting.mp4) | [MP4 원본 (1024×1024, 2.73 MB)](renders/luna_v4_turntable_360.mp4) |

- **39본 풀 리그 (`Luna_V4_Rig`):** 휴머노이드 + 2본 발목 고정 IK + 4분절 지연 위상 트윈테일(`TwinTail_01..04`) + 4방향 플리츠 스커트 스웨이 + 포코 컴패니언 본 + `Head` 본 추적 구형 얼굴 노멀 프록시
- **3D 기하 보정 & 무결점 워터타이트 스키닝:**
  - **측면 눈 패임 3D 복원 (`fix_sunken_eye_sockets_3d`):** 정면 4K 눈 UV 정렬을 100% 보존하면서 `-Y` 축 전용 볼록 애니메 돔 스컬프팅으로 90° 측면 실루엣 함몰 완전 제거
  - **Split-Arch 2-Ring 워터타이트 소매·겨드랑이 캡핑:** `xatlas` UV 심 용접 후 겨드랑이 아치 루프를 순수 몸통 벽과 순수 소매 안쪽 벽으로 완전 분리·2-링 볼록 캡핑(신규 열린 엣지 0개) + A-Pose 차폐 틈새 텍스처 정리 + 전면 재킷 밑단 잠금 + 지오데식 다익스트라 & 22회 라플라시안 스무딩

![Side Profile & Raised-Arm Armpit 4-Panel Audit](renders/00_side_and_armpit_audit.png)

---

## V1 → V4 진화 과정 (2D Concept → Pure `bpy` → Studio Hybrid V4)

순수 프로시저럴 Python(`bpy`) 모델링(V1~V3)의 유기적 조형·표정 한계를 넘어, 로컬 8GB GPU 환경에서 오픈소스 멀티뷰 3D 생성 모델과 Blender 5.3 OptiX 가시성 기반 4K 텍스처 베이킹을 결합해 상업용 버튜버/피규어 수준으로 끌어올린 결과물입니다.

![Luna 3D Evolution V1 to V4](renders/00_luna_evolution_v1_to_v4.png)

---

## 주요 결과물 (Assets & Renders)

| 파일 | 용량 | 설명 |
| --- | --- | --- |
| [`assets/luna_vtuber_v4.blend`](assets/luna_vtuber_v4.blend) | 13.75 MB | Blender 5.3 정적 스튜디오 최종 씬 (4K 알베도 + 시안 LED 발광 맵 패킹) |
| [`assets/luna_vtuber_v4_rigged.blend`](assets/luna_vtuber_v4_rigged.blend) | 14.56 MB | **39본 풀 리깅 + 3D 눈/겨드랑이 보정 + 180프레임 심리스 애니메이션 완료 Blender 5.3 씬** |
| [`assets/luna_vtuber_v4_rigged.glb`](assets/luna_vtuber_v4_rigged.glb) | 15.29 MB | **리깅 + 베이크 애니메이션 내장 공용 GLB** (Windows 3D 뷰어/웹/Unity 바로 재생) |
| [`assets/luna_vtuber_v4.glb`](assets/luna_vtuber_v4.glb) | 13.60 MB | 정적 공용 3D 뷰어 / 웹(Three.js) / Unity 호환 PBR glTF(GLB) |
| [`assets/textures/luna_v4_albedo_4k.png`](assets/textures/luna_v4_albedo_4k.png) | 9.07 MB | 7-뷰 가시성 레이캐스트 + Voronoi 크레비스 인페인팅 완료 4096×4096 알베도 아틀라스 |
| [`assets/textures/luna_v4_emissive_4k.png`](assets/textures/luna_v4_emissive_4k.png) | 0.27 MB | 4096×4096 시안 LED 발광 마스크 (고양이귀 헤드폰·이어컵 링·별 헤어핀·별 머리끈·부츠 밑창) |
| [`renders/`](renders/) | 24.8 MB | 1600×1600 7각도 스튜디오 렌더 + 마스터 쇼케이스 + V1→V4 진화 시트 |

### 클로즈업 & 턴어라운드 미리보기

| Face Close-Up (4K Eyes) | Upper Broadcast (+ Poko) | Side Profile | Rear Turnaround |
| :---: | :---: | :---: | :---: |
| ![Face](renders/02_face_closeup.png) | ![Upper](renders/03_upper_broadcast.png) | ![Side](renders/05_side_profile.png) | ![Rear](renders/06_rear_turnaround.png) |

---

## 하이브리드 제작 파이프라인 (`scripts/`)

실제 로컬 환경(**Windows 11 · NVIDIA GeForce RTX 5060 Ti 8GB VRAM (Blackwell sm_120) · PyTorch 2.11+cu128 · Blender 5.3.0**)에서 C++ 커스텀 확장 빌드 없이 100% Pure-Python + Blender로 재현한 워크플로입니다.

1. **멀티뷰 3D 모델 벤치마크 (`scripts/run_3d_benchmark.py`, `scripts/render_mesh_benchmark.py`)**
   - `Tencent/Hunyuan3D-2mini` (0.6B), `VAST-AI/TripoSG` (1.5B, 512³ 계층형 SDF), `Tencent/Hunyuan3D-2mv` (4-View `front/left/back/right`, `octree_resolution=440`, 60 steps) 3종을 동일 조건으로 생성·클레이 비교.
   - 얼굴 평면·리본·후면 세일러 후드·트윈테일 분리·측면 프로필 완성도가 가장 뛰어난 **4-View `Hunyuan3D-2mv` (636,386 faces)**를 우승 메쉬로 선정.
2. **메쉬 클린업 & 4K 연속 차트 UV (`scripts/prep_champion_xatlas.py`)**
   - `PyMeshLab` 비다양체 정리 + Quadric Edge Collapse(`124,992` faces) + 체적 보존 Taubin 스무딩.
   - `xatlas`로 4K 기준 8px 거터 패딩의 연속 유기적 UV 아틀라스 생성.
3. **7-뷰 직교 클레이 가이드 & 1:1 오버페인팅 (`scripts/render_clay_guides_for_paint.py`, `scripts/prep_7views_for_bake.py`)**
   - `front`, `back`, `left`, `right`, `front_l45`, `front_r45`, `face`(근접) 7개 직교 클레이 가이드와 정확한 투영 카메라 메타데이터(`cameras.json`) 추출.
   - 각 클레이 실루엣 위에 1:1 정합된 플랫 셀 알베도 생성(**워핑 없이 RAW IoU 0.93~0.99, 얼굴 0.9925**).
4. **Cycles OptiX 4K 가시성 기반 텍스처 베이킹 (`scripts/bake_4k_multiview.py`)**
   - Cycles OptiX GPU로 32-bit float `Position`/`Normal`/`UV Mask` 맵 베이크.
   - Blender `BVHTree.ray_cast` 가시성 체크(얼굴 `vis_step=1` 픽셀 단위) + 법선 각도 가중치(`dot^7.5`, 얼굴 32× 우선권) 블렌딩 + 시안 LED 마스크 자동 분리 + Voronoi 인접 채움으로 미채움 검은 크레비스 0% 달성.
5. **스튜디오 NPR 셰이딩 & 패키징 (`scripts/v4_final_assemble.py`, `scripts/compose_master_showcase.py`)**
   - 구형 얼굴 노멀 트랜스퍼(`DATA_TRANSFER`), 2톤 라벤더 셀 셰이딩, Blender 5.3 네이티브 `CompositorNodeGlare`(Bloom), 순수 3D 조형 마스코트 **포코(Poko)**, 무한 호리존 방사형 투명 스튜디오 스테이지 조립 및 `.blend`/`.glb` 일괄 내보내기.

---

## 다른 PC / 다른 AI 에이전트 세션에서 100% 재현하기

이 리포지토리는 단순 결과물 백업이 아니라 **다른 PC와 다른 에이전트 세션이 시행착오 없이 동일한 상업급 3D 품질을 재현할 수 있도록 설계된 스튜디오 플레이북 + 포터블 파이프라인**입니다.

- **AI 에이전트 즉시 실행용 SOP:** [`AGENTS.md`](AGENTS.md) — 에이전트 세션에 *"이 레포의 `AGENTS.md`를 읽고 새 캐릭터를 V4 파이프라인으로 제작해"*라고 지시하면 그대로 실행 가능
- **전체 기술 노하우 & 트러블슈팅 백과:** [`docs/PLAYBOOK.md`](docs/PLAYBOOK.md) — RTX 50-시리즈 `cu128`, `transformers==4.49.0` DINOv2 패치, Zero-C++ `Hunyuan3D-2mv`/`TripoSG` 실행, 1:1 클레이 오버페인팅, OptiX 4K 베이킹, 구형 얼굴 노멀, Blender 5.3 API 변경점 전부 수록
- **7-뷰 1:1 오버페인팅 프롬프트 템플릿:** [`docs/PROMPTS.md`](docs/PROMPTS.md) — 그대로 복사·치환 가능한 턴어라운드 및 7-뷰 연쇄 프롬프트

### 3줄 원커맨드 환경 셋업 (Windows / Linux, 8GB+ NVIDIA GPU, C++ 빌드 불필요)
```powershell
git clone https://github.com/kkp8121-rgb/luna-vtuber-3d.git
cd luna-vtuber-3d
python scripts/setup_and_patch.py
```
(`setup_and_patch.py`가 `.venv3d` 생성, PyTorch `cu128` + [`requirements.txt`](requirements.txt) 핀 버전 설치, `Hunyuan3D-2`/`TripoSG` 클론 및 2종 호환성 자동 패치까지 일괄 수행합니다.)

---

## 디렉터리 구조

```text
luna-vtuber-3d/
├── AGENTS.md                       # 다른 PC/세션 에이전트용 단계별 실행 SOP & 검수 게이트
├── requirements.txt                # 검증 완료 핀 버전(transformers 4.49 / diffusers 0.32 / hf-hub 0.36)
├── docs/
│   ├── PLAYBOOK.md                 # V1→V4 실전 기술 노하우·벤치마크·Blender 5.3 트러블슈팅
│   └── PROMPTS.md                  # 4-뷰 턴어라운드 & 7-뷰 1:1 클레이 오버페인팅 프롬프트 템플릿
├── assets/
│   ├── luna_vtuber_v4.blend        # Blender 5.3 packed scene (13.75 MB)
│   ├── luna_vtuber_v4.glb          # Universal 3D viewer GLB (13.60 MB)
│   ├── textures/                   # 4K albedo & cyan LED emissive maps
│   └── references/                 # 2D concept turnaround & 4-view cutouts
├── renders/                        # 1600x1600 studio renders, Master & Evolution sheets
└── scripts/                        # 하드코딩 경로 제거 완료 · 전 PC 호환 파이프라인 스크립트
    ├── setup_and_patch.py          # 원커맨드 venv + cu128 + 업스트림 자동 패치
    ├── prepare_inputs.py           # 4-뷰 RGBA 컷아웃 자동 생성
    ├── run_3d_benchmark.py         # 4-View Hunyuan3D-2mv / 2mini / TripoSG 512^3
    ├── render_mesh_benchmark.py    # 5각도 클레이 벤치마크 비교 시트
    ├── prep_champion_xatlas.py     # PyMeshLab 클린업 + xatlas 4K 연속 차트 UV
    ├── render_clay_guides_for_paint.py # 7개 직교 AO-클레이 가이드 & cameras.json
    ├── prep_7views_for_bake.py     # 7-뷰 IoU 감사 + 24px RGB 외곽 패딩
    ├── bake_4k_multiview.py        # Cycles OptiX + BVHTree 4K 알베도/LED 베이킹
    ├── fix_black_crevices.py       # 0.8초 Voronoi 크레비스/거터 완전 채움
    ├── v4_final_assemble.py        # 구형 얼굴 노멀 + 2톤 셀 NPR + Bloom + .blend/.glb
    ├── v4_rig_and_animate.py       # 39본 휴머노이드+IK+트윈테일 리깅 & 180f MP4/GIF/GLB
    └── compose_master_showcase.py  # 8패널 마스터 쇼케이스 합성
```
