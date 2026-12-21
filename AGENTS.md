# AGENTS.md — Autonomous 3D Anime / VTuber Production SOP

이 문서는 **다른 PC·다른 AI 에이전트 세션**(Antigravity, Claude Code, Codex 등)이 이 리포지토리를 클론한 뒤, **시행착오 없이 동일한 상업급 V4 3D 캐릭터 품질을 처음부터 끝까지 100% 재현**하기 위한 실행 규약(SOP)입니다.

> 상세한 기술 원리·트러블슈팅은 [`docs/PLAYBOOK.md`](docs/PLAYBOOK.md), 7-뷰 오버페인팅 프롬프트 템플릿은 [`docs/PROMPTS.md`](docs/PROMPTS.md)를 반드시 함께 읽으세요.

---

## 절대 규칙 (Hard Rules — 시간 낭비 금지)

1. **순수 `bpy` 프로시저럴 모델링으로 애니메이션 캐릭터를 만들지 마라.** (V1~V3에서 실증 완료: 유기적 머리카락·얼굴·주름·비율에서 상업 품질 도달 불가.) 반드시 **멀티뷰 3D AI 조형 + 1:1 클레이 오버페인팅 + Cycles OptiX 4K 베이킹** 하이브리드 파이프라인을 사용한다.
2. **Visual Studio C++ / `custom_rasterizer` / `diso` / `spconv` 빌드를 시도하지 마라.** Windows 8GB GPU 환경에서 이 파이프라인은 **100% Pure-Python + Blender 5.3**만으로 완결된다.
3. **버전 핀을 깨지 마라.** `transformers==4.49.0`, `diffusers==0.32.2`, `huggingface-hub==0.36.2` + PyTorch `cu128`을 유지한다. (`transformers>=5.0`은 DINOv2 키 이름 변경으로 `Hunyuan3D-2` 로드 즉시 크래시, `huggingface-hub 2.x`는 Windows Xet 행/메모리 누수 유발.)
4. **7-뷰 오버페인팅은 병렬 폭주(3개 이상 동시 호출)하지 말고 1개씩 순차 생성하라.** 직전 완성 뷰를 스타일·색감 앵커로 연쇄 참조시키면 7개 시점의 색감·선화가 100% 통일되고 서버 503을 피할 수 있다.
5. **원본 2D 원화를 광학 흐름(optical flow)으로 비선형 워핑해 3D 클레이에 억지로 맞추지 마라.** 무릎·소매 경계에 떨림이 생긴다. 반드시 Blender 클레이 가이드(`guide_*.png`) **위에 직접 1:1 오버페인팅**한다(워핑 없이 RAW IoU 0.93~0.99 달성).
6. **매 단계 육안 검수(Visual Audit Gate)를 생략하지 마라.** 클레이 벤치마크 → 7-뷰 오버레이(`_audit_all_7_views.png`) → 4K 알베도/에미시브 아틀라스 → 최종 1600×1600 7각도 렌더를 모두 직접 확인하고 결함을 수정한다.

---

## 7단계 표준 실행 순서 (End-to-End Reproduction)

### Step 0. 환경 부트스트랩 (1회 실행)
요구 사항: NVIDIA GPU(8GB+ VRAM), Python 3.12, Blender 5.3+, Git.
```powershell
python scripts/setup_and_patch.py
```
이 스크립트 하나로 다음이 자동 완료된다:
- `work/.venv3d` 생성 + PyTorch `cu128` + `requirements.txt` 핀 버전 설치
- `work/vendor/Hunyuan3D-2`, `work/vendor/TripoSG` 클론
- `Hunyuan3D-2` 단일 fp16 safetensors 필터 패치 (15~20GB 중복 `.ckpt` 다운로드 방지)
- `TripoSG` `diso` 선택적 폴백 패치 (C++ 빌드 불필요)

### Step 1. 4-뷰 정사영 A-Pose 입력 준비 (`work/inputs/`)
- 새 캐릭터라면 [`docs/PROMPTS.md`](docs/PROMPTS.md) 섹션 1~2의 프롬프트로 **정면 대칭 A-Pose**, **후면 A-Pose**, **좌/우 측면 턴어라운드**를 생성한다. (루나 재현 시 `assets/references/luna_*_apose.png`를 그대로 사용 가능.)
- `scripts/prepare_inputs.py`로 배경 제거된 1024×1024 RGBA 컷아웃 4장을 생성하고 육안 확인한다.
- **좌/우 방향 규약 (중요!):**
  - `left_apose.png` = 캐릭터의 **왼쪽 면** (이미지 안에서 캐릭터가 **왼쪽**을 바라봄)
  - `right_apose.png` = 캐릭터의 **오른쪽 면** (이미지 안에서 캐릭터가 **오른쪽**을 바라봄)

### Step 2. 4-뷰 `Hunyuan3D-2mv` 고해상도 3D 메쉬 생성
```powershell
$env:HF_HUB_DISABLE_XET="1"
.\work\.venv3d\Scripts\python.exe scripts/run_3d_benchmark.py --only mv4 --inputs-dir assets/references --work-dir work --octree 440 --steps 60
```
- RTX 5060 Ti 8GB 기준 약 5.16GB VRAM, 3~4분 소요, 약 63만 페이스 메쉬(`work/raw_meshes/champion_hy2mv_4view_hi.glb`) 생성.
- (선택) `--only all`로 `2mini`, `TripoSG 1.5B (use_flash_decoder=False)`까지 생성한 뒤 클레이 비교 시트로 우승 메쉬 선정:
```powershell
blender --background --python scripts/render_mesh_benchmark.py -- --mesh-dir work/raw_meshes --out-dir work/benchmark_renders
```
- **Visual Gate 1:** `work/benchmark_renders/bench_*.png`에서 얼굴 평면·앞머리·장식·측면 프로필·후면 의상·떠다니는 조각 유무 확인.

### Step 3. `PyMeshLab` 클린업 + `xatlas` 4K 연속 차트 UV 언랩
```powershell
.\work\.venv3d\Scripts\python.exe scripts/prep_champion_xatlas.py --in-mesh work/raw_meshes/champion_hy2mv_4view_hi.glb --out-obj work/champion_xatlas.obj --target-faces 125000
```
- `meshing_repair_non_manifold_edges()` + `meshing_repair_non_manifold_vertices()` 선행 필수.
- 4096 해상도 + 8px 패딩의 `xatlas` 연속 UV 차트 생성(Blender `smart_project`보다 얼굴/팔다리 이음새가 현저히 적음).

### Step 4. 7개 직교 AO-클레이 가이드 & 카메라 투영 JSON 렌더링
```powershell
blender --background --python scripts/render_clay_guides_for_paint.py -- --mesh work/champion_xatlas.obj --rot-z 0 --out-blend work/clean_uv.blend --out-dir work/paint_guides
```
- **Visual Gate 2:** `guide_front.png`가 정면(`-Y`), `guide_face.png`가 얼굴/눈/헤어 장식을 정확히 프레임하는지 확인. 정면이 돌아가 있으면 `--rot-z`에 `90`/`180`/`-90`을 넣어 재실행.
- **카메라 방향 주의:**
  - `guide_left.png`(카메라 `-X`)는 캐릭터의 **오른쪽 측면**(오른쪽을 바라봄)
  - `guide_right.png`(카메라 `+X`)는 캐릭터의 **왼쪽 측면**(왼쪽을 바라봄)

### Step 5. 7-뷰 1:1 클레이 오버페인팅 + 외곽 RGB 패딩
- [`docs/PROMPTS.md`](docs/PROMPTS.md) 템플릿을 사용해 **순차(1개씩)** 생성하고 `work/paint_raw/painted_{view}.png`(또는 `.jpg`)로 저장한다.
  - 권장 순서: `face` → `front_l45` → `front_r45` → `back` → `front` → `left` → `right`
- 생성 후 전처리 및 정합도 감사:
```powershell
.\work\.venv3d\Scripts\python.exe scripts/prep_7views_for_bake.py --guide-dir work/paint_guides --raw-paint-dir work/paint_raw --out-dir work/paint_final
```
- **Visual Gate 3:** `work/paint_final/_audit_all_7_views.png`와 콘솔 IoU 확인. 모든 뷰 **RAW IoU ≥ 0.90** (특히 `face ≥ 0.97`) 통과 시 다음 단계 진행. 기준 미달 뷰만 재생성.

### Step 6. Cycles OptiX 4K 가시성 기반 베이킹 + 0.8초 Voronoi 크레비스 보정
```powershell
blender --background --python scripts/bake_4k_multiview.py -- --blend work/clean_uv.blend --cam-json work/paint_guides/cameras.json --paint-dir work/paint_final --out-albedo work/albedo_4k.png --out-emissive work/emissive_4k.png --res 4096
.\work\.venv3d\Scripts\python.exe scripts/fix_black_crevices.py --albedo work/albedo_4k.png
```
- **Visual Gate 4:** `work/albedo_4k.png`와 `work/emissive_4k.png` 확인 (눈동자/얼굴 선명도, 시안 LED 마스크에 홍채가 섞이지 않았는지 확인).

### Step 7. Blender 5.3 스튜디오 NPR 조립 + 7각도 1600×1600 렌더 + `.blend`/`.glb` 패키징
```powershell
blender --background --python scripts/v4_final_assemble.py -- --clean-blend work/clean_uv.blend --albedo work/albedo_4k.png --emissive work/emissive_4k.png --out-dir work/final_renders --out-blend work/character_v4.blend --out-glb work/character_v4.glb
.\work\.venv3d\Scripts\python.exe scripts/compose_master_showcase.py --concept assets/references/00_luna_concept_sheet.jpg --render-dir work/final_renders --out-master work/00_master_showcase.png
```
- 새 캐릭터에 포코 마스코트가 불필요하면 `--no-poko` 플래그를 추가한다.
- **Visual Gate 5 (최종 합격 기준):**
  - 7장 렌더(`01`~`07`) 전부 육안 확인: 검은 크레비스 0%, 얼굴 계단/이중 눈동자 0%, LED Bloom 정상 발광, 바닥 수평 절단선 없음, 발바닥 `Z=0.000` 밀착.
  - 결함 발견 시 해당 파라미터만 수술적으로 수정 후 재렌더하고 통과할 때까지 완료 선언하지 않는다.

### Step 8. 풀 3D 리깅 + 심리스 버튜버 애니메이션 (선택/확장)
1. **먼저 4-패널 측면/겨드랑이 검수 시트 + 6-키프레임 포즈 검수 시트만 렌더링(약 45초):**
```powershell
blender --background --python scripts/v4_rig_and_animate.py -- --base-blend assets/luna_vtuber_v4.blend --out-dir work/anim_v4 --audit-only
```
2. **Visual Gate 6 (`00_side_and_armpit_audit.png` & `00_rig_pose_audit.png` — 둘 다 필수 확인!):**
   - **90° 측면 얼굴 클로즈업:** 뉴럴 SDF 눈 패임 0% (`fix_sunken_eye_sockets_3d` `-Y` 볼록화 적용), 정면 4K 눈 UV 무왜곡 확인
   - **90° 측면 전신 & 팔 거상 겨드랑이 클로즈업:** Split-Arch 2-Ring 워터타이트 캡핑(`remaining_open_edges == 8`), 구멍·박쥐 날개·회색 블리드·암흑 접촉 테두리 0%, 전면 재킷 밑단 당김 0% 확인
   - **6-키프레임 전신 포즈:** 손끝·소매 바늘 스파이크 0%, 양팔 전방 스윙 자연스러움, 트윈테일 독립 흔들림, 2본 IK 발바닥 스테이지 밀착, 얼굴 노멀 추적 정상 확인
3. **합격 후 풀 180프레임 MP4/GIF + 리깅 `.blend`/`.glb` 일괄 생성:**
```powershell
blender --background --python scripts/v4_rig_and_animate.py -- --base-blend assets/luna_vtuber_v4.blend --out-dir work/anim_v4 --render-turntable --res 1024 --samples 28
```
- **주의:** `export_scene.gltf` 호출 시 반드시 `export_def_bones=False` 유지 (`Poko_Bob` 등 비-디폼 보조 본에 자식이 붙어 있을 때 `export_def_bones=True`면 Blender 5.3에서 `KeyError: None` 발생).

---

## V5 모듈형 클린 토폴로지 파이프라인 (권장 — 측면 가면 0% · 다리/겨드랑이 결함 0% · 표정/손가락/실제 모션캡처)

단일 뉴럴 SDF(V4) 대신 **상업 버튜버·게임 엔진 호환 클린 쿼드 토폴로지 + 42종 표정 + 실제 `.vrma` 모션캡처 + 스프링본 물리**를 재현하려면 아래 4단계만 실행한다 (C++ 빌드 및 대형 GPU 불필요, 전체 ~3분 완료):

```powershell
# 1. CC0 쿼드 애니메 베이스(Sendagaya_Shino.vrm) + MIT .vrma 모션캡처 6종 자동 다운로드 & UV 텍스처 추출
python scripts/setup_v5_base.py --blender "blender"

# 2. 루나 커스텀 2K UV 텍스처 11종 생성 (별빛 홍채·홍조·시안 2줄 니삭스·세일러 블라우스·플리츠 스커트·은발 그라데이션)
python scripts/v5_generate_textures.py

# 3. 모듈형 3D 헤어·보머 재킷(T-Pose DATA_TRANSFER)·세일러 칼라·민트 리본·별 참·LED 부츠·헤드폰·포코 조립 + 정적 6-패널 검수(3.5초)
blender --background --python scripts/v5_build_luna.py

# 4. 3-클립 VRMA 모션캡처 블렌딩 + 24개 3D 스프링본 물리 + 42종 표정/윙크/립싱크 + 8-패널 검수 및 풀 MP4/GIF/GLB 생성
blender --background --python scripts/v5_animate_and_render.py -- --audit-only
blender --background --python scripts/v5_animate_and_render.py -- --render-turntable --res 1024 --samples 28
```
- **Visual Gate V5 (`work/v5/anim_v5/00_v5_ruthless_8panel_audit.png`):**
  - 90° 측면 얼굴 클로즈업(가면 현상 0%, 입체 코/입/속눈썹/떠있는 옆머리), 팔 거상 겨드랑이(구멍·블라우스 겹침 0%), 공중 점프 팔꿈치(내부 피부 돌출 0%), 다리 안쪽(회색 줄무늬·별 참 융합 0%), 윙크/웃음 표정, 양쪽 트윈테일 대칭 물리를 모두 확인한 뒤 최종 렌더한다.

---

## V6 하이브리드 스튜디오 파이프라인 (최신 권장 — V5 클린 토폴로지/표정/모캡 + 384³ 뉴럴 히어로 프롭 + SubD/Cycles AO!)

V5의 무결점 리깅·표정·모션캡처 기반 위에 **384³ `Hunyuan3D-2mini` 독립 스컬프트 프롭(플랫폼 스니커즈·고양이귀 헤드폰) + 2K 멀티뷰 OptiX 베이킹 + 미분동형 얼굴 비율 모프 + SubD 주름 보머 재킷/Cycles AO + `SHRINKWRAP` 무클리핑 벨트**를 결합한 최종 스튜디오 파이프라인:

```powershell
# 0. CC0 베이스 & MIT VRMA 준비 (V5와 동일, 1회만 실행)
python scripts/setup_v5_base.py --blender "blender"

# 1. 384^3 독립 히어로 프롭(부츠·헤드폰) 생성 + PyMeshLab/xatlas 2K 언랩 (~2m30s, 4GB VRAM)
.\work\.venv3d\Scripts\python.exe scripts/v6_gen_hero_props.py --hy3d-dir work/vendor/Hunyuan3D-2 --boot-concept <boot.jpg> --hp-concept <hp.jpg> --out-dir work/v6/props

# 2. 프롭 부유 조각 제거 + 정방향 정렬 + 직교 AO 클레이 가이드 7장 렌더 (4초)
blender --background --python scripts/v6_prep_and_bake_props.py -- --stage prep

# 3. 7개 직교 클레이 위에 1:1 알베도 페인팅 저장(work/v6/props/painted_views/painted_{boot|hp}_{view}.jpg) 후
#    외향 법선 용접 보정 + 외곽 flood-fill + 3D KDTree 무결점 2K OptiX 베이킹 + LED 에미시브 추출 (~2분)
blender --background --python scripts/v6_prep_and_bake_props.py -- --stage bake --res 2048

# 4. 2K 일러스트 의상·보머 재킷 아틀라스·사틴 리본·지그재그 엔젤링 헤어·별빛 홍채 텍스처 생성 (2초)
.\work\.venv3d\Scripts\python.exe scripts/v6_generate_textures.py --src-tex work/v5/base/extracted_textures --out-tex work/v6/textures

# 5. V6 풀 조립 (미분동형 얼굴 모프 + 10-리본 S-커브 트윈테일 + SubD 재킷/Cycles AO + SHRINKWRAP 벨트 + 384^3 프롭) + 8-패널 정적/Blink 감사 (8초)
blender --background --python scripts/v6_build_luna.py -- --base-vrm work/v5/base/Sendagaya_Shino.vrm --vrma-dir work/v5/vrma --v5-dir scripts --tex-dir work/v6/textures --props-dir work/v6/props --out-blend work/v6/luna_vtuber_v6_base.blend --audit-out work/v6/01_v6_static_8panel_audit.png

# 6. 240f VRMA 모캡 + 24본 3D 스프링 물리 + 42개 표정/윙크/립싱크 + 8-패널 감사 → 1024x1024 풀 쇼케이스/턴어라운드/GLB 출력
blender --background --python scripts/v6_animate_and_render.py -- --base-blend work/v6/luna_vtuber_v6_base.blend --base-vrm work/v5/base/Sendagaya_Shino.vrm --vrma-dir work/v5/vrma --v5-dir scripts --out-dir work/v6/anim_v6 --audit-only
blender --background --python scripts/v6_animate_and_render.py -- --base-blend work/v6/luna_vtuber_v6_base.blend --base-vrm work/v5/base/Sendagaya_Shino.vrm --vrma-dir work/v5/vrma --v5-dir scripts --out-dir work/v6/anim_v6 --render-turntable --res 1024 --samples 28
```
- **Visual Gate V6 (`preview_boot_textured.png`, `preview_hp_textured.png`, `01_v6_static_8panel_audit.png`, `00_v6_ruthless_8panel_audit.png`):**
  - 히어로 프롭 검은 패치 0% 및 고양이귀·이어컵·부츠 시안 LED 정상 발광 확인
  - `Blink=1.0` 패널 눈꺼풀 틈새 0% 확인
  - 90° 측면 전신에서 스커트-벨트 클리핑 0%, 바나나 트윈테일 0%, 파이프 소매 0%, 부츠 밑창 접지 정상 확인 후 최종 렌더!
