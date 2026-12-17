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

