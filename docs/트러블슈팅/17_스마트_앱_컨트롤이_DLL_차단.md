# 17. `scikit-learn`을 불러오지 못함: Windows 스마트 앱 컨트롤이 DLL 차단 (2026-12-03)
> 3단계 선형 프로브 도구 준비 중 발생. 결정은 [학습 31](../학습/31_3단계_모델.md) 7절

## 증상
- `uv add --dev onnx scikit-learn` 설치는 성공
- `import onnx`는 정상, `import sklearn`에서 실패

```text
ImportError: DLL load failed while importing _arpacklib:
응용 프로그램 제어 정책에서 이 파일을 차단했습니다.
```

## 원인
- `sklearn` → `scipy.sparse.linalg` → `scipy`의 `_arpacklib.cp312-win_amd64.pyd`(DLL)를 불러오다 막힘
- 레지스트리 `HKLM:\SYSTEM\CurrentControlSet\Control\CI\Policy`의 `VerifiedAndReputablePolicyState = 1` → Windows **스마트 앱 컨트롤** 켜짐(차단 모드)
- 스마트 앱 컨트롤은 서명이 없거나 평판이 확인되지 않은 실행 파일·DLL을 막는다. 같은 `.venv`의 `onnx`·`onnxruntime` DLL은 통과했고 `scipy`의 DLL 하나가 걸림

## 해결 후보
| 후보 | 내용 | 트레이드오프 |
| :--- | :--- | :--- |
| **스마트 앱 컨트롤 끄기** | Windows 보안 설정에서 끔 | `scikit-learn` 그대로 사용. 한 번 끄면 Windows를 다시 설치하지 않는 한 다시 켤 수 없음 |
| `scipy` 다른 버전 | 버전을 바꿔 설치 | 다른 버전 DLL도 막힐 가능성이 높음 |
| `scikit-learn` 없이 | 로지스틱 회귀를 numpy로 직접 구현 | 우회는 되지만 7단계에서도 같은 문제 |

## 결정
- 스마트 앱 컨트롤을 끔 (사용자가 직접)

## 결과·교훈
- 끈 뒤 `VerifiedAndReputablePolicyState = 0`, `import sklearn`(1.9.1)·`LogisticRegression` 정상
- 설치 성공 ≠ 불러오기 성공. 새 패키지는 설치 뒤 `import`까지 확인한다
- 학습 환경(`train/`)에 PaddlePaddle을 설치할 때 DLL 오류가 나면 이 원인을 먼저 의심한다 (지금은 꺼져 있어 재발하지 않을 것으로 보임)
