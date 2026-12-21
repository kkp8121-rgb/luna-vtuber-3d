# Studio Hybrid 3D Anime / VTuber Production Playbook (V1 → V4 Technical Know-How)

이 문서는 **소비자용 8GB VRAM GPU(RTX 5060 Ti, Windows) + Blender 5.3** 환경에서 2D 원화 시트를 상업급 3D 애니메 버튜버 모델로 변환하면서 직접 부딪혀 검증한 **모든 핵심 기술·수치·실패 원인·해결 노하우**를 정리한 엔지니어링 매뉴얼입니다.

---

## 1. 아키텍처 핵심 통찰: 왜 하이브리드 V4인가?

| 접근법 | 실제 결과 (V1~V4 검증) | 한계 / 강점 |
| --- | --- | --- |
| **V1~V3 순수 `bpy` / `bmesh` 절차적 모델링** | V1(프리미티브) → V2(BlenderHarness) → V3(bmesh 눈꺼풀·라인아트) | 아무리 코드를 정교화해도 머리카락 흐름·얼굴 곡면·옷 주름·손가락의 유기적 조형이 2D 애니메 원화 수준에 미달 |
| **로컬 `Hunyuan3D-Paint` 풀 파이프라인** | Windows 8GB GPU에서 불가 | 21~29GB VRAM 요구 + `custom_rasterizer` C++/CUDA 컴파일 필요 |
| **V4 스튜디오 하이브리드 (본 파이프라인)** | **상업용 버튜버/피규어 수준 달성** | **4-View `Hunyuan3D-2mv` (5.16GB VRAM, Pure Python)** + **`xatlas` 4K UV** + **7-View 1:1 클레이 오버페인팅** + **Blender 5.3 Cycles OptiX `BVHTree` 4K 베이킹** + **애니메 NPR 셰이딩** |

---

## 2. 오픈소스 3D 생성 모델 실전 벤치마크 (RTX 5060 Ti 8GB)

동일한 루나 원화로 3종 모델·5개 후보를 생성하고 5각도 클레이 시트로 직접 비교한 실증 결과입니다.

| 모델 | 입력 | VRAM | 소요 시간 | 폴리곤 수 | 실측 장단점 |
| --- | --- | --- | --- | --- | --- |
| `Hunyuan3D-2mini` (0.6B) | 단일 정면 | 4.05 GB | ~40s | ~53만 | 빠르고 실루엣 양호하나, 어두운 애니메 눈동자 영역이 깊게 패이고 측면/후면 추론이 뭉개짐 |
| `TripoSG` (1.5B, `flash_decoder=True` + `nan→-10`) | 단일 정면 | 3.97 GB | ~43s | ~170만 | **실패 패턴:** `diso` 없이 `nan`을 `-10.0` 절벽값으로 치환하면 마인크래프트형 복셀 계단 아티팩트 발생 |
| `TripoSG` (1.5B, `use_flash_decoder=False`, depth=9) | 단일 정면 | 3.97 GB | ~50s | ~84만 | 치마 주름·스타킹 경계는 매우 날카로우나, 가슴 리본이 가시처럼 부서지고 등면에 없는 스트랩 환각 발생 |
| `Hunyuan3D-2mv` (3-View: `front/left/back`) | 3-뷰 A-Pose | 5.16 GB | ~157s | ~49만 | 단일뷰 대비 얼굴 평면·측면·후면 후드·리본이 극적으로 매끈·정확해짐 |
| **`Hunyuan3D-2mv` (4-View: `front/left/back/right`, `octree=440`, 60 steps)** | **4-뷰 A-Pose** | **5.16 GB** | **~234s** | **~63.6만** | **최종 우승:** 앞머리 별 헤어핀·헤드폰 이어컵 링·리본·자켓 포켓·주름치마·별 참·부츠 버클·후면 후드까지 전 방향 환각 0%, 대칭 A-Pose로 리깅 즉시 호환 |

### 핵심 노하우: 2D 스티커 마스코트의 3D 변환 실패 사례
- 루나 옆에 떠 있는 포코(`poko_front.png`)처럼 **외곽 발광 오라(halo)가 있는 단순 2D 스티커형 일러스트**를 Image-to-3D에 넣으면, AI가 이를 **납작한 아크릴 키링(2D 판)**으로 해석합니다.
- 해결: 이런 단순 기하 마스코트는 3D AI에 억지로 돌리지 말고, Blender에서 **부드러운 구형 모찌 + 3D 고양이 귀 + 3D 입체 눈/하이라이트/볼터치/고양이 입(`ω` 베지어 커브)**으로 직접 조형하는 편이 훨씬 깔끔하고 모든 각도에서 깨지지 않습니다.

---

## 3. Windows + RTX 50-Series(Blackwell) 환경 함정 & 즉시 해결법

다른 PC에서 가장 많이 막히는 6가지 환경 버그와 정확한 해결책입니다 (`scripts/setup_and_patch.py`에 자동화되어 있음):

1. **RTX 5060 Ti / 50-Series (Blackwell `sm_120`) CUDA 호환성**
   - `cu121`/`cu124` 휠은 `sm_120` 커널이 없어 실행 불가.
   - **해결:** 반드시 `pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128` 사용 (검증 완료: `torch 2.11.0+cu128`, `CAP (12, 0)`).
2. **`transformers >= 5.0`의 DINOv2 키 이름 변경 크래시**
   - `transformers 5.x`에서 `Dinov2Model`의 `attention.attention.query/key/value`, `mlp.weights_in/out`이 `q_proj/k_proj/v_proj`, `gate_proj/up_proj/down_proj`로 변경되어 `Hunyuan3D-2`의 `SingleImageEncoder.load_state_dict()`가 즉시 실패.
   - **해결:** `transformers==4.49.0`, `diffusers==0.32.2` 고정.
3. **Windows `hf_xet` 0바이트 다운로드 교착 & `httpx2` `MemoryError`**
   - `huggingface_hub 2.x`의 기본 Xet 클라이언트/httpx2가 대용량 `.safetensors` 다운로드 중 Windows에서 교착하거나 메모리 폭주 발생.
   - **해결:** `huggingface-hub==0.36.2` 핀 + 환경변수 `HF_HUB_DISABLE_XET=1`.
4. **`Hunyuan3D-2`의 15~20GB 중복 체크포인트 다운로드 낭비**
   - 업스트림 `hy3dgen/shapegen/utils.py`의 `smart_load_model`이 `allow_patterns=[f"{subfolder}/*"]`를 써서 `.ckpt`와 `.safetensors`를 중복 다운로드함.
   - **해결:** `allow_patterns=[f"{subfolder}/config.yaml", f"{subfolder}/{ckpt_name}"]`로 패치해 정확히 필요한 2개 파일만 수신.
5. **C++ 컴파일러 없이 `Hunyuan3D-2` & `TripoSG` 실행**
   - `Hunyuan3D-2`: `mc_algo="mc"` 전달 → 순수 Python `skimage.measure.marching_cubes` 실행.
   - `TripoSG`: `inference_utils.py`의 `from diso import DiffDMC`를 `try/except`로 감싸고 추론 시 **`use_flash_decoder=False`** 지정.
6. **`Hunyuan3D-2mv`의 `left` / `right` 시점 정의**
   - `preprocessors.py` 기준 `{'front': 0, 'left': 1, 'back': 2, 'right': 3}`이며, **`'left'`는 이미지 안에서 캐릭터가 왼쪽을 바라보는(캐릭터 기준 왼쪽 면) 그림**입니다. 반대로 넣으면 좌우 비대칭 파츠(별 헤어핀, 허리 스트랩)가 반전됩니다.

---

## 4. 메쉬 클린업 · `xatlas` 4K UV · 7-뷰 1:1 오버페인팅 노하우

### A. `PyMeshLab` + `xatlas` UV가 Blender `Smart UV`를 압도하는 이유
- Marching Cubes 출력(~63만 면)에는 미세 비다양체(non-manifold) 엣지가 섞여 있어 `meshing_re_orient_faces_coherently()` 호출 시 예외가 납니다.
- **정확한 순서:** 중복 제거 → 미세 고립 조각 제거(`mincomponentdiag=2%`) → Quadric Edge Collapse(`125,000` faces, `preserveboundary=True, preservenormal=True`) → 체적 보존 Taubin 스무딩(`lambda=0.45, mu=-0.48, steps=3`) → **`meshing_repair_non_manifold_edges()` + `meshing_repair_non_manifold_vertices()`** → `xatlas` 파라미터화(`resolution=4096, padding=8`).
- `xatlas`는 얼굴·팔·다리·스커트·트윈테일을 큰 연속 차트로 묶어주므로 4K 텍스처 투영 시 깨진 조각 경계가 거의 사라집니다.

### B. 왜 "원화 워핑"이 아니라 "클레이 위 1:1 오버페인팅"인가?
- 4-뷰 원본 일러스트를 Farneback 광학 흐름(optical flow)으로 3D 클레이에 워핑하면 실루엣 IoU는 올라가지만 무릎·소매·치마 주름 내부에 미세한 구겨짐이 생깁니다.
- 반면, **Blender에서 4방향 균일 조명 + AO가 들어간 7개 직교 클레이 가이드(`guide_*.png`, 배경 `#B4B6BA`)**를 렌더링한 뒤 이미지 생성 모델에게 **클레이 실루엣 위에 1:1 그대로 플랫 애니메 채색**을 시키면:
  - 별도 워핑 없이 **RAW IoU 0.932~0.963, 얼굴 `face` 뷰는 0.9925** 달성.
  - **연쇄 참조 팁:** `face`를 먼저 완성 → 이후 `front_l45` → `front_r45` → `back` → `front` → `left` → `right` 순으로 **1개씩 순차 생성**하면서 앞서 완성된 뷰를 색감·선화 레퍼런스로 함께 첨부하면, 7개 시점 간 색차·패턴 불일치가 사실상 0이 되고 서버 503 버스트도 회피합니다.
  - **경계 회색 할로 방지 (`prep_7views_for_bake.py`):** `#B4B6BA` 배경을 4코너 flood-fill로 제거 → 마스크 2px 침식(안티앨리어싱 회색 테두리 제거) → 순수 전경 RGB를 바깥으로 24px 팽창 패딩(bleed) 후 베이킹 입력으로 전달.

---

## 5. Cycles OptiX 4K 가시성 기반 베이킹 핵심 파라미터 (`bake_4k_multiview.py`)

이 수치 하나하나가 최종 퀄리티를 가릅니다:

1. **Cycles OptiX GPU 32-bit Float 맵 베이크:** `Geometry.Position`, `Geometry.Normal`, `UV Mask`를 `margin=0`, `samples=1`, `Non-Color` 32-bit float로 베이크.
2. **얼굴 계단 현상(Eyelid Stair-step) 제거:**
   - 전신 6개 뷰는 `vis_step=2`(4K→2K 가시성 그리드)로 속도를 확보하되, **`face` 카메라만큼은 반드시 `vis_step=1` (100% 픽셀 단위 `BVHTree.ray_cast`) + `ray_bias=0.0022`**를 써야 앞머리 그림자/오버행 경계가 눈꺼풀 위로 계단처럼 계단화되지 않습니다.
3. **이중 눈동자 블러링(Double-Pupil Ghosting) 제거:**
   - 일반 뷰 법선 가중치 지수를 높게 설정(`ndotv ** 7.5`)해 정면 대향 카메라가 주도하고 모서리만 부드럽게 블렌드.
   - `face` 카메라는 **32× 우선 가중치 + 제곱 방사형 페더(`feather ** 2`)**를 부여해 눈·속눈썹·볼터치·입·별 헤어핀이 100% 4K 면도날 선명도를 유지.
4. **트윈테일 안쪽 검은 크레비스 0% 제거 (`fix_black_crevices.py`):**
   - 260회 CPU `np.roll` 확산은 4K에서 ~8분 걸리지만, 55회 국소 확산 + 1/8 축소 전역 폴백 후 **`scipy.ndimage.distance_transform_edt` Voronoi 최근접 유효 픽셀 채움**을 1회 돌리면 **0.8초 만에** 모든 미채움 검은 픽셀과 UV 거터가 100% 인접 유효 색으로 채워집니다.
5. **눈 홍채가 하얗게 타지 않는 시안 LED 자동 추출:**
   - 단순 시안 색상 필터만 걸면 눈동자 하단의 시안 홍채까지 발광해 버립니다.
   - **해결:** 3D 월드 좌표(`pos_map`)로 공간 게이팅을 추가해 **헤드폰·고양이귀·별 머리끈·별 헤어핀(`Z > 1.465` 또는 `|X| > 0.068` 또는 왼쪽 앞머리 별 위치) + 부츠 밑창(`Z < 0.048`)**만 `luna_v4_emissive_4k.png`로 분리합니다.

---

## 6. Blender 5.3 스튜디오 애니메 NPR 셰이딩 & API 변경점 (`v4_final_assemble.py`)

### A. 상업 애니메 NPR 셰이더 4대 핵심
1. **Principled BSDF 대신 Emission + `ShaderToRGB` 2톤 셀 셰이딩:** 이미 플랫 애니메 채색이 완료된 4K 알베도에 일반 PBR 셰이더를 씌우면 피부와 흰 머리카락이 탁한 회색으로 죽습니다. `Diffuse → ShaderToRGB → B-Spline ColorRamp`에서 그림자를 탁한 검정 대신 **시원한 파스텔 라벤더 `(0.78, 0.77, 0.88)`**로 틴팅해 곱(`Factor=0.85`)하고, 얇은 시안-화이트 프레넬 림라이트(`LayerWeight.Facing`)와 별도 시안 LED Emission(`Strength=2.65`)을 `AddShader`로 합칩니다.
2. **구형 얼굴 노멀 트랜스퍼 (Genshin / Hololive 기법):** 뉴럴 메쉬 얼굴의 미세한 눈가 굴곡 그림자를 완전히 없애기 위해, 머리 내부에 숨긴 UV Sphere 프록시(`_FaceNormalProxy`)의 법선을 얼굴 정점 그룹(`FaceSmoothNormals`)에만 `DATA_TRANSFER` (`CUSTOM_NORMAL`, `POLYINTERP_NEAREST`, `mix_factor=0.85`)로 전사합니다.
3. **무한 호리존(Cyclorama) 바닥:** 유한한 평면 바닥은 무릎 뒤에 거슬리는 수평 절단선을 만듭니다. 원형 바닥의 `Object` 좌표 길이를 `ColorRamp`로 매핑해 `Principled BSDF`와 `Transparent BSDF`를 방사형으로 섞어 배경 그라데이션에 자연스럽게 녹입니다.
4. **무손실 클레이 렌더:** 오브젝트의 머티리얼 슬롯을 덮어쓰지 말고 반드시 `bpy.context.view_layer.material_override = clay_mat`을 사용합니다.

### B. Blender 5.3에서 주의해야 할 API 변경점 (4.x 코드 그대로 쓰면 에러!)
- **엔진 이름:** `scene.render.engine = "BLENDER_EEVEE"` (`BLENDER_EEVEE_NEXT` 아님).
- **Compositor Bloom:** `scene.compositor_effects.new("StarlightBloom")`에 `CompositorNodeTree`를 `eff.node_group = ng`로 연결. `CompositorNodeGlare`는 `.glare_type` 속성이 사라졌고 **입력 소켓**으로 제어합니다:
  ```python
  glare.inputs["Type"].default_value = "Bloom"
  glare.inputs["Quality"].default_value = "High"
  glare.inputs["Threshold"].default_value = 1.15
  glare.inputs["Strength"].default_value = 0.26
  glare.inputs["Size"].default_value = 0.65
  ```
- **부모가 있는 자식 오브젝트에 `transform_apply(scale=True)` 금지:** 자식 오브젝트 원점이 `(0,0,0)`으로 베이킹되면서 이후 `rotation_euler`가 부모 원점 기준으로 공전해 눈 위치가 안쪽으로 쏠리는 버그가 발생합니다(포코 눈 디버깅으로 실증). 자식 파츠는 로컬 `location / rotation_euler / scale`을 그대로 유지하세요.
- **포터블 패키징:** 최종 저장 전 반드시 `bpy.ops.file.pack_all()`을 호출해 4K PNG를 `.blend` 내부에 내장하고, `.glb` 내보내기 시에는 일시적으로 `Principled BSDF` 머티리얼을 연결해 외부 뷰어 호환성을 확보한 뒤 다시 스튜디오 NPR 머티리얼로 복원 저장합니다.

---

## 7. 뉴럴 3D A-Pose 캐릭터 풀 리깅 & 심리스 애니메이션 노하우 (`v4_rig_and_animate.py`)

12.5만 페이스 뉴럴 3D 메쉬(Marching Cubes + `xatlas` UV)를 Blender에서 상업 버튜버 수준으로 리깅할 때 일반 자동 웨이트(`ARMATURE_AUTO`)가 실패하거나 깨지는 6가지 원인과 실전 해법입니다:

1. **긴 트윈테일이 바운딩박스 중심을 뒤로 당긴다 — 반드시 3D 단면 실측 후 본 배치**
   - 루나의 긴 트윈테일이 `Y = +0.268`까지 뻗어 있어 바운딩박스 중심은 `Y = 0`이지만, 실제 척추·팔·다리 중심선은 **`Y ≈ -0.085`**에 위치합니다. 본 배치 전 높이(`Z`)별 `Y < 0.04` 단면을 실측하지 않으면 관절이 7.5cm 뒤로 어긋납니다.
2. **UV 심(Seam) 용접 후 지오데식(Geodesic) 다익스트라 스키닝 (손끝 바늘 스파이크·UV 찢어짐 0%)**
   - `xatlas`는 UV 차트 경계마다 버텍스를 복제 분리(`79,073` UV 버텍스 vs `62,381` 고유 3D 좌표)합니다. 이 상태로 엣지 스무딩/BFS를 돌리면 UV 심에서 끊겨 손끝 몇 픽셀이 스커트에 붙어 바늘처럼 늘어납니다.
   - **해법:** `np.round(P * 20000)`으로 고유 3D 좌표를 **기하 용접(weld)**한 62K 워터타이트 그래프에서 멀티소스 다익스트라(`heapq`)로 8개 해부학 영역(Torso/Head/Tail_L·R/Arm_L·R/Leg_L·R)을 분할하고, 22회 라플라시안 엣지 스무딩 후 `inv_map`으로 모든 UV 분리 버텍스에 **100% 동일한 웨이트**를 복사합니다.
3. **뉴럴 A-Pose 소매–몸통 융합 브리지 Split-Arch 2-Ring 워터타이트 분리 캡핑 (`holes_fill` 실패 & 박쥐 날개 웹 완전 해결)**
   - A-Pose에서 헐렁한 소매가 스커트/자켓 옆면과 맞닿아 Marching Cubes 브리지로 융합됩니다. `xatlas` OBJ는 UV 심마다 버텍스가 분리(`31,906`개 가짜 경계 엣지)되어 있어, 절개 전 반드시 `bmesh.ops.remove_doubles(bm, verts=bm.verts, dist=0.0001)`로 기하 용접(루프 UV 100% 보존)해야 진짜 다양체 경계(`8`개)만 남습니다.
   - 겨드랑이 천장(`Z≈0.995`)까지 브리지를 절개하면 몸통 측 경계와 소매 측 경계가 **겨드랑이 앞·뒤 꼭짓점에서 하나의 8자형(Arch) 루프로 연결**됩니다. 이를 `holes_fill`이나 단일 팬 캡으로 막으면 열림(구멍)이 남거나 중앙 허브가 팔과 몸통을 박쥐 날개(batwing web)처럼 다시 이어버립니다.
   - **해법 (Split-Arch 2-Ring Capper):** 1-페이스 슬리버 및 보우타이(degree-4) 핀치를 정리해 100% degree-2 단순 사이클만 남긴 뒤, 2-교차점 겨드랑이 아치 루프의 앞·뒤 교차 엣지를 `bmesh.utils.edge_split`으로 분할하고 4정점 아치형 겨드랑이 주름선으로 **순수 몸통 루프**와 **순수 소매 안쪽 루프**를 완전히 분리합니다. 각 루프를 독립된 **2-링 볼록 캡 + 1-링 경계 칼라 8회 라플라시안 스무딩**으로 닫고 5×5 균일 다크네이비 원단 UV를 부여하면 **신규 열린 엣지 0개(잔여 8개), 구멍 0%, 박쥐 날개 0%**를 달성합니다.
4. **뉴럴 SDF 3D 눈 패임(측면 함몰) 제거 — `-Y` 축 전용 볼록 안구 돔 스컬프팅 (`fix_sunken_eye_sockets_3d`)**
   - `Hunyuan3D-2mv` 등 뉴럴 SDF는 어두운 애니메 눈동자 영역을 안쪽으로 **2.0~2.5 cm** 움푹 파놓습니다. 정면에서는 구형 얼굴 노멀 트랜스퍼가 이를 가려주지만, **90° 측면 실루엣에서는 눈이 푹 꺼져 보입니다.**
   - `painted_face`가 `-Y` 직교 투영되었으므로, 기하 용접 후 오목한 눈 영역 버텍스만 **오직 `-Y` 축 방향으로만** 볼록 애니메 곡면(`y_dome`)까지 끌어올리고(`if y > y_dome`), 앞머리 오버행(`y < y_dome - 0.006`)을 제외한 12회 Y-전용 라플라시안 스무딩을 적용하면 **정면 4K 눈 UV 정렬을 1픽셀도 깨지 않으면서 90° 측면 프로필을 완벽한 볼록 애니메 실루엣으로 복원**합니다.
5. **A-Pose 차폐 겨드랑이 틈새 텍스처 정리 + 지오데식 시드 균형 & 전면 재킷 밑단 잠금**
   - A-Pose 정적 베이킹 시 7개 카메라에 모두 가려진 소매 안쪽 벽면에는 배경 회색 Voronoi 블리드(`lum > 0.34`)와 치마 접촉 암흑 그림자(`lum < 0.155`)가 구워져, 팔을 들었을 때 안이 파였거나 찢어진 것처럼 착시를 유발합니다. 안쪽 소매 벽면(내향 노멀 `> 0.38`, 커프 상단 `Z > 0.822`) 및 겨드랑이 틈새의 차폐 페이스를 균일 원단 UV로 치환하면 팔을 높이 들어도 100% 매끈한 단색 원단으로 렌더링됩니다.
   - 돌출된 전면 재킷 밑단(`Y=-0.205`)이 몸통 시드 반경(`0.095m`) 밖에 있으면 팔 시드가 전면 재킷 허리선까지 침범합니다. 몸통 시드 반경 `0.190m` · 팔 시드 반경 `0.135m`로 균형을 맞추고 전면 재킷 영역(`absX < 0.152, Y < -0.112, Z < 1.05`)을 몸통으로 잠그면 재킷 침범이 **204정점 → 0정점**으로 완전 차단됩니다.
6. **기울어진 A-Pose 팔 본의 명시적 롤 정렬 (`b.align_roll(Vector((0, -1, 0)))`) & 오른손 법칙 부호**
   - 대각선 A-Pose 팔 본에 임의 오일러 회전을 주면 팔이 등 뒤로 꺾입니다. 좌/우 팔 본 모두 `align_roll((0, -1, 0))`로 로컬 `+Z`를 정면(`-Y`)에 통일하면, 오른손 법칙상 **왼팔(`.L`)과 오른팔(`.R`) 모두 양수 `+RX`가 전방(카메라 방향) 스윙**이 됩니다(왼팔에 `-RX`를 넣으면 팔이 등 뒤로 꺾여 트윈테일 속으로 숨음).
7. **구형 얼굴 노멀 프록시(`_FaceNormalProxy`)를 `Head` 본에 직접 페어런팅**
   - `parent_type="BONE", parent_bone="Head"`로 연결하고, 모디파이어 스택에서 **`Armature`를 `AnimeFaceNormals(DATA_TRANSFER)` 위로** 올려야 고개를 갸웃거리거나 돌릴 때도 애니메 얼굴 셀 음영이 깨지지 않고 완벽하게 따라갑니다.
8. **2-Bone 발목 고정 IK + 지연 위상 트윈테일 + Blender 5.3 glTF 주의점**
   - `LowerLeg.L/R`에 `IK_Foot` + `Pole_Knee` 2본 IK를 걸면 골반이 좌우로 흔들리고 바운스해도 부츠 밑창이 스테이지(`Z=0.000`)에 100% 밀착됩니다.
   - `TwinTail_01..04`에 분절당 `0.055` 사이클(~10프레임) 지연 위상과 증가 진폭을 주면 자연스러운 오버래핑 액션이 살아납니다.
   - **Blender 5.3 주의:** 액션 F-Curve 접근 시 `action.layers -> strips -> channelbags -> fcurves` 호환 처리가 필요하며, 비-디폼 보조 본(`Poko_Bob`)에 자식이 붙어 있을 때 `export_scene.gltf`는 **`export_def_bones=False`**로 내보내야 `KeyError: None`을 피합니다.
   - **`smoothstep(edge0, edge1, x)` 주의:** 하강 램프(`edge0 > edge1`) 호출 시 `max(1e-6, edge1 - edge0)`로 클램핑하면 항상 `0`이 되므로 반드시 상승·하강 분기를 분리해 구현합니다.

---

## 8. V5 패러다임 전환 — 왜 단일 뉴럴 SDF를 넘어 "모듈형 VRM + 실제 모션캡처"로 갔는가?

V4(`Hunyuan3D-2mv` 12.5만 페이스 단일 메시)는 정면 스틸샷에서는 극적으로 발전했지만, 360° 영상과 클로즈업 검수에서 **단일 Marching Cubes 메시의 구조적 천장 4가지**가 드러났습니다:
1. **측면 얼굴 "가면" 현상:** 옆머리가 뺨/턱선에 녹아 붙어 어두운 경계선을 만들고, 눈·입이 2D 텍스처로 붙어 있어 90° 측면에서 가면을 쓴 것처럼 보이며 깜빡임·립싱크가 불가능.
2. **다리 안쪽 & 파츠 경계 융합:** A-Pose 정적 베이킹에서 가려진 다리 안쪽(허벅지/종아리 사이)에 회색 Voronoi 배경 블리드가 줄무늬처럼 생기고, 별 참이 허벅지에 녹아 붙으며, 의상과 신체가 한 껍질이라 관절 굴곡 시 경계가 깨짐.
3. **로봇형 사인파 애니메이션 & 고정된 주걱 손:** 손가락 본이 없고 수동 사인파 회전만으로는 실제 버튜버 아이돌의 체중 이동·표정·자연스러운 손짓에 도달 불가.
4. **고비용 렌더링:** 12.5만 삼각형 + Cycles 베이킹/렌더링은 이터레이션당 10~20분 소요.

### V5 모듈형 스튜디오 아키텍처 (Charakuru / lochara / VRM 1.0 + VRMA 실전 노하우)

| 핵심 기술 | 구현 스크립트 | 해결된 문제 & 검증 수치 |
| --- | --- | --- |
| **1. CC0 쿼드 애니메 베이스 네이티브 임포트** | `scripts/setup_v5_base.py` | Pixiv CC0 1.0 공개 베이스(`Sendagaya_Shino.vrm`)를 확장자만 `.glb`로 복사해 Blender 5.3 네이티브 `import_scene.gltf`로 **0.11초** 만에 임포트(애드온 불필요). 54 휴머노이드 + **30개 손가락 본** + **42개 실제 표정 셰이프키** + 6개 스커트 스프링본 + 완벽 분리된 양다리/3D 측면 얼굴 확보. |
| **2. UV 공간 1:1 직접 2K 텍스처 제작** | `scripts/v5_generate_textures.py` | 멀티뷰 투영 대신 베이스 UV 정밀 실측(`Z=0.60m -> PIL y=1372/2048`)으로 루나의 보라→시안 별빛 홍채, 홍조(`////`), 360° 이음새 없는 시안 2줄 니삭스, 화이트 세일러 블라우스, 라벤더 2줄 플리츠 스커트 채색 → **다리 안쪽 회색 블리드 0%**. |
| **3. 8각 실키 리본 3D 헤어 + 소프트 라벤더 아웃라인** | `scripts/v5_build_luna.py` | `Catmull-Rom` 스플라인 기반 8정점 둥근 다이아몬드 단면 리본으로 앞머리·정수리·둥근 뒷머리·**뺨에서 1.5cm 떨어져 떠 있는 히메 옆머리**·2×6 스프링본 트윈테일 생성. **핵심 팁:** 은발 헤어의 `Solidify` 역법선 아웃라인은 검정 대신 **중간 라벤더 `(0.54, 0.51, 0.72)`**를 써야 가시처럼 보이지 않고 홀로라이브식 실키한 머릿결이 나옴. |
| **4. T-Pose 의상 조형 + `DATA_TRANSFER` 웨이트 전사 + 내부 팔 피부 컬링** | `scripts/v5_build_luna.py` | VRM 베이스가 완전 수평 T-Pose이므로 오프숄더 보머 재킷·배기 소매·사각 세일러 칼라·레이스 밑단을 T-Pose에서 모델링 후 `DATA_TRANSFER(VGROUP_WEIGHTS, POLYINTERP_NEAREST)`로 바디 웨이트를 전사. 불투명 긴 소매 내부의 숨김 팔 피부(`|X| ∈ [0.165..0.468]`)와 숨김 블라우스 소매/밑단을 게임 엔진 표준대로 컬링 → **120° 팔 거상·115° 팔꿈치 굴곡에서도 구멍·피부 돌출 0%**. |
| **5. 월드-델타 `.vrma` 모션캡처 범용 리타게팅** | `scripts/v5_vrma_retarget.py` | VRM 0.x(`+Y` 정면)와 VRMA 1.0(`-Y` 정면)의 180° Z축 차이와 임의 본 롤을 **월드 공간 델타 회전 행렬(`R_tgt_w = R_src_pose @ R_src_rest^-1 @ R_tgt_rest`)** + 부모→자식 위상 순회 + 다리 길이 비율 `Hips` 이동 스케일링으로 수학적 무오차 리타게팅. 3개 MIT `.vrma` 클립(`Goodbye` → `Jump` → `LookAround`)을 16프레임 쿼터니언 SLERP로 240프레임(8초) 심리스 루프 결합. |
| **6. 3D Verlet 스프링본 물리 + 계단식 강성 + 바디/다리 콜라이더** | `scripts/v5_animate_and_render.py` | 32프레임 주기적 프리롤(Frame 1↔240 속도 연속) + 트윈테일 루트 강성 `54.0 / 10°` → 끝단 `24.0 / 17°` 계단식 조율 + 몸통/허벅지 구형 콜라이더로 **점프 공중 부양·착지 바운스·고개 돌림 휩**을 자연스럽게 시뮬레이션. |
| **7. 실제 VRM 표정·립싱크·안구 트래킹 + Blender 5.3 GLB 내보내기 트릭** | `scripts/v5_animate_and_render.py` | GLB 헤더 `extensions.VRM.blendShapeMaster`에서 정확한 셰이프키 인덱스(`Fun=1, Joy=2, Surprised=4, Blink=12, Blink_L=14, A..O=29..33`)를 읽어 깜빡임·윙크·웃음·립싱크 및 안구 시선 본 애니메이션 구현. **Blender 5.3 GLB 주의:** 선택되지 않은 오브젝트(`_FaceNormalProxy`)가 선택된 아마추어 본에 페어런팅되어 있으면 `export_scene.gltf`가 `sampling_cache`에서 `KeyError: None`을 던지므로 내보내기 직전 일시 언페어런트 후 복원 필수! |
| **8. 10배 빠른 EEVEE 프로덕션 이터레이션** | 전체 V5 | 정적 6-패널 검수 **3.5초**, 420프레임 1024×1024 풀 애니메이션 렌더 **~2분**, 최종 `.glb` **6.33 MB**(V4 대비 2.4배 경량화). |

---

## 9. V6 하이브리드 스튜디오 완성판 — 왜 V5의 "모듈형 구조" 위에 "384³ 뉴럴 히어로 프롭 + SubD 주름 의상 + Cycles AO + 미분동형 얼굴 모프"를 얹었는가?

V5는 측면 가면·다리 안쪽·겨드랑이 구멍·표정·모캡 문제를 100% 해결했지만, 냉정하게 재평가한 결과 **코드(`bmesh`)로 쌓은 의상·프롭의 시각적 공예 디테일**이 V4 대비 하락한 4가지 약점이 드러났습니다:
1. **원통/구 조합 프롭 한계:** 스니커즈(원통 5층 스택)·고양이귀 헤드폰(평면 삼각귀 + 링)·리본(늘린 UV-Sphere)이 상업 게임용 스컬프팅 에셋이 아닌 저폴리 프로토타입처럼 보임.
2. **단색 파이프 보머 소매 & 플라스틱 음영:** 중력 처짐·팔꿈치 주름·커프 개더 주름·스티치·AO 접촉 그림자 없이 단색 튜브처럼 보임.
3. **사이드 뷰 바나나 트윈테일 & 벨트 클리핑:** 트윈테일이 두꺼운 한 덩어리로 뭉치고, 수동 반지름 벨트가 플리츠 스커트 주름과 Z-fighting 발생.
4. **베이스 얼굴 비율:** Sendagaya Shino 원본의 성인형 좁은 눈·긴 턱 비율이 그대로 남아 루나 고유의 둥글고 큰 모에 애니메 비율이 약함.

### V6 핵심 돌파 기술 6가지 (`scripts/v6_*.py`)

| 돌파 기술 | 구현 스크립트 | 핵심 실전 노하우 (다른 PC/세션 필수 숙지!) |
| --- | --- | --- |
| **1. 384³ 독립 뉴럴 히어로 프롭 생성 (`Hunyuan3D-2mini` FP16)** | `scripts/v6_gen_hero_props.py` | 전신을 한 번에 생성(V4)하면 팔·다리가 융합되지만, **강체 히어로 프롭(플랫폼 스니커즈 1짝·고양이귀 헤드폰)**만 개별 2D 컨셉으로 분리 생성(`octree=384, steps=45, variant="fp16", mc_algo="mc"`)하면 RTX 5060 Ti 8GB에서 **4.05GB VRAM · 2분 20초** 만에 ZBrush급 버클·신발끈·트레드 밑창·쿠션·힌지 스컬프트를 획득! |
| **2. `xatlas` UV-심 분할 메쉬의 3대 베이킹 함정 & 100% 수학적 해법** | `scripts/v6_prep_and_bake_props.py` | ① **부유 조각 제거 시 UV-심 보존:** `xatlas`는 UV 차트마다 정점을 분리하므로 단순 엣지 연결성으로 아일랜드를 세면 본체까지 삭제됨 → **양자화 3D 좌표 `(round(x*5000), ...)` 공존 정점 용접 그래프**로 연결성을 계산해 진짜 부유 아일랜드 3개만 정밀 제거.<br>② **열린 UV 차트의 법선 뒤집힘 보정 (`fix_split_uv_island_normals`):** `bmesh.ops.recalc_face_normals`가 분할된 오목 차트(고양이귀 내부 LED 삼각형 등)의 법선을 `-Y`로 뒤집어 투영 누락 발생 → 임시 용접 복사본의 워터타이트 외향 노멀과 내적 비교해 뒤집힌 5,342개 페이스를 원복!<br>③ **내부 음영 마스킹 버그 차단 & 무결점 3D-KDTree 보간:** 클레이 색차 키잉은 오목 음영까지 배경으로 오인함 → **외곽 4변 연결 BFS flood-fill**로 외부 배경만 제거하고 3D 정점 직교 투영 바운딩박스에 1:1 정렬 + 미투영 상단면(+Z 발등 등)은 **`mathutils.kdtree.KDTree` 3D 최단거리 텍셀 전사**로 검은 패치 **0.000%** 달성! |
| **3. 미분동형(Diffeomorphic) 전 셰이프키 동시 얼굴 비율 모프** | `scripts/v6_build_luna.py` (`morph_face_to_luna`) | `Basis`만 수정하면 `Blink=1.0` 시 눈꺼풀이 12% 덜 감겨 틈이 생김. **연속 가우시안 3D 변환 `F(p)`를 `Basis` + 41개 상대 셰이프키 전체에 동일 적용**하면 눈 크기 `+13%Z/+7.5%X`, 둥근 볼, 갸름한 턱(`+3.2mm`)으로 비율을 업그레이드하면서도 위상적으로 **`Blink=1.0` 틈새 0.000%** 보장! |
| **4. SubD 중력 드레이프 보머 재킷 + 2K 일러스트 UV 아틀라스 + Cycles OptiX AO** | `scripts/v6_generate_textures.py`, `scripts/v6_build_luna.py` | 소매 하단 중력 처짐(`rz_bot > rz_top`), 팔꿈치·손목 개더 주름, 3D 베벨 카고 암포켓, 실제 속이 빈(open-loop) 접힌 사틴 세일러 리본 + 베벨 초승달 브로치를 SubD로 조형하고 2K 일러스트 텍스처(립 니트 허리밴드·지퍼 이빨·레이싱 스트라이프·골드 스냅버튼) 위에 **실제 Cycles OptiX AO**를 라벤더 틴트로 곱해 상업 게임급 입체감 구현. |
| **5. `SHRINKWRAP` 기반 0%-클리핑 사이버 벨트** | `scripts/v6_build_luna.py` (`build_v6_skirt_details`) | `Bottoms` 플리츠 스커트 프록시에 `SHRINKWRAP(OUTSIDE_SURFACE, offset=0.0085m)` → `SMOOTH` → 2차 안전 `SHRINKWRAP(0.0070m)` → 외향 전용 `SOLIDIFY(offset=+1.0)` → 스커트 프록시에서 `DATA_TRANSFER` 웨이트 전사. 360° 및 240프레임 전 구간 Z-fighting/관통 **0%**. |
| **6. 후방 S-커브 10-리본 실키 트윈테일 + 하완 콜라이더** | `scripts/v6_build_luna.py`, `scripts/v6_animate_and_render.py` | 측면에서 바나나처럼 뭉치지 않도록 10개의 길이·폭·위상이 다른 실키 S-커브 리본을 등 뒤(`Y = -0.05 -> -0.29`)로 우아하게 흐르게 배치하고, 스프링 물리 콜라이더에 `LowerArm`을 추가해 팔 하강 시에도 소매 간섭 0% 달성. |

