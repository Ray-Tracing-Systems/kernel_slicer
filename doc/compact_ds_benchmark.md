# `-compact_ds`: замеры на HydraCore3 и как быстро проверить на другой GPU

Состояние на 2026-12-17. Ветка `compact_ds` (`f6fd2b88`) в master пока не влита: ускорения на основном пути (аппаратный RT) нет.
Скрипты и бенчмарк лежат в [compact_ds_benchmark/](compact_ds_benchmark/).

## Итог на RTX 4090 (драйвер 580.196.07), 1920×1080

Варианты: `c0` — `-compact_ds 0` (контроль), `c1`/`c2` — `-compact_ds 1`/`2`. Во всех вариантах картинки побитово
совпадают: 12 режимов × 4 сцены (test_035, Outdoor_temple, Indoor_room, Street_01 с irrmap). Время кадра — медиана
по 3 раундам (варианты чередовались) из 5 серий по 50–100 кадров.

| Конфиг | Режим `bench_rt` | c1 к c0 | c2 к c0 |
|---|---|---|---|
| `kmake/ds_mega.json` (HW RT, мегаядра) | все | шум (±2%, контроль разбегается до −7…+4%) | шум |
| `ds_wave_swrt_nc.json` (программный BVH, wavefront) | `raster_shadows`, `rt_shadows` | **−8…−10%** (Indoor, Temple) | **−7…−10%** |
| то же | `pathtrace` | −2…−6% | −2…−7% |
| то же | `*_direct`, `*_stochastic`, `*_apt2`, `raycast`, `irrmap` | 0…−2% | 0…−2% |

- Эффект на swrt-тенях устойчивый: диапазоны раундов не пересекаются (Indoor `raster_shadows`: c0 1.71–1.74 мс, c1 1.55–1.58 мс).
- На Street_01 тени (45–95 мс/кадр) сильно плавают между раундами, по самому стабильному раунду там тоже около −8%.
- `c1` и `c2` дают почти одно и то же, поэтому для проверки достаточно `c0` против `c2`.
- `kmake/ds_wave_swrt.json` из HydraCore3 в исходном виде compact не затрагивает: в нём нет `"kernels"`/`nonConstantData`,
  поэтому все векторы считаются записываемыми. [ds_wave_swrt_nc.json](compact_ds_benchmark/ds_wave_swrt_nc.json) — его копия
  с секцией `kernels` из `ds_mega.json`, `-const_shit 1` и записываемыми аргументами wave-ядер в `"all"` (список собран по
  ошибкам slang «not an l-value»). Сама эта копия, без compact, меняет время относительно исходного конфига: direct и
  shadows быстрее на 8–19%, pathtrace медленнее на 9–18%.

## Самые интересные ядра

Число буферов в шейдере (без view-алиасов одного binding'а):

| Шейдер | Режим `bench_rt` | c0 | c1 | c2 | Эффект на 4090 |
|---|---|---|---|---|---|
| swrt `kernel2D_EvalLightingFromRT_DirectShadows` | `rt_shadows` | 34 | 30 | 27 | **−7…−10%** |
| swrt `kernel2D_EvalLightingFromFilled_DirectShadows` | `raster_shadows` | 34 | 30 | 27 | **−9…−10%** |
| swrt `kernel2D_EvalLightingFromRT_Direct` | `rt_direct` (контроль) | 34 | 30 | 27 | 0…−1% |
| swrt `kernel_NextBounce`, `kernel_SampleLightSource`, `kernel_RayTrace2` | `pathtrace` | 28 / 35 / 26 | 22 / 29 / 25 | 21 / 28 / 24 | −2…−6% |
| mega `kernel2D_EvalLightingFromRT_DirectShadows` | `rt_shadows` | 27 | 23 | 20 | нет |
| mega `PathTraceMega` | `pathtrace` | 26 | 19 | 16 | нет |

Direct и DirectShadows теряют одинаковое число binding'ов, но ускоряется только DirectShadows. Значит, дело не в
стоимости привязки, а в самом ядре: в DirectShadows много теневых лучей через программный BVH на каждый пиксель.

## Быстрая проверка на другой GPU (замеры — несколько минут, плюс сборка kslicer и HydraCore3)

Пути ниже: `KS` — клон kernel_slicer, `HC` — HydraCore3, `B` — любая рабочая папка.
```bash
KS=~/kernel_slicer; HC=~/gml_private/HydraCore3; B=~/compact_bench; P=$KS/doc/compact_ds_benchmark
```

1. kslicer из `master` + `compact_ds`. Ветка отстаёт от master, а текущей HydraCore3 нужен растеризатор из master.
   Слияние конфликтует только в `.vscode/launch*.json`:
   ```bash
   cd $KS && git worktree add $B/ks master && cd $B/ks && git merge --no-commit compact_ds
   git checkout --ours .vscode/launch.json .vscode/launch_glsl.json
   mkdir cmake-build-release && cd cmake-build-release && cmake -DCMAKE_BUILD_TYPE=Release .. && make -j
   ```
2. Отдельная сборка HydraCore3 (не `build_release`: цель `hydra_cli` линкуется в `$HC/bin-release`, а скрипт
   собирает только `hydra`), и конфиг swrt рядом с остальными (в нём пути относительно `kmake/`):
   ```bash
   cmake -S $HC -B $B/hc_build -DUSE_VULKAN=ON -DCMAKE_BUILD_TYPE=Release
   cp $P/ds_wave_swrt_nc.json $HC/kmake/
   ```
3. Два варианта. Каждый вызов генерирует код, компилирует шейдеры, пересобирает `hydra` и `bench_rt` и кладёт бинарник
   с его шейдерами в отдельную папку:
   ```bash
   $P/prepare_variant.sh $B/ks $HC $B/hc_build $HC/kmake/ds_wave_swrt_nc.json 0 $B/swrt_c0
   $P/prepare_variant.sh $B/ks $HC $B/hc_build $HC/kmake/ds_wave_swrt_nc.json 2 $B/swrt_c2
   ```
4. Сравнение: варианты чередуются, печатается таблица, csv пишется в текущую папку. На 4090 один раунд с этими
   режимами — около 15 с на вариант, с `pathtrace` на Indoor_room — около 30 с:
   ```bash
   cd $B
   $P/run_compare.sh swrt_c0 swrt_c2 $HC/scenes/Outdoor_temple/scenelib_night/statex_00001.xml 3 -swrt 1 -modes rt_shadows,raster_shadows,rt_direct
   $P/run_compare.sh swrt_c0 swrt_c2 $HC/scenes/Indoor_room/scenelib/statex_night_hydra3.xml 3 -swrt 1 -modes rt_shadows,raster_shadows,rt_direct,pathtrace
   ```
   Пример вывода на 4090 (Indoor_room, 2 раунда):
   ```
   mode                 swrt_c0 ms   swrt_c2 ms    B/A-1   rounds A | rounds B
   raster_shadows            1.767        1.600   -9.45%   1.76,1.77 | 1.60,1.60
   rt_direct                 1.430        1.437   +0.51%   1.44,1.42 | 1.44,1.44
   rt_shadows                2.013        1.880   -6.58%   2.01,2.02 | 1.86,1.90
   pathtrace                51.229       50.157   -2.09%   50.27,52.19 | 48.84,51.48
   ```
   `rt_direct` здесь контроль: если он тоже «ускорился» на столько же, это шум или дрейф частот.
5. Если на GPU есть аппаратный RT, то же для `$HC/kmake/ds_mega.json` (`-swrt 0`, режимы `rt_shadows,pathtrace`).
   Конфиг mega уже содержит `nonConstantData`, его копировать не нужно.
6. Сгенерированные файлы в `$HC/deffered/` после этого — от последнего варианта. Перегенерируй их своим обычным kslicer и удали `$HC/kmake/ds_wave_swrt_nc.json`.

Проверка корректности: `bench_rt ... -det 1` (фиксированный прогрев, одинаковое состояние генераторов) пишет
`z_<tag>_<mode>.bin` (float4) и `.png` для каждого режима. Файлы `.bin` разных вариантов должны совпадать побайтно (`cmp`).

## `bench_rt`

[bench_rt.cpp](compact_ds_benchmark/bench_rt.cpp) создаёт `DefferedShading_V1_generated` (или `_swrt` с `-swrt 1`)
так же, как `hydra_cli --gpu`. Для каждого режима один раз записывается command buffer (как в `HydraCore3RenderDriverGPU::RenderCmd`),
затем он исполняется `-frames` раз в каждой из `-series` серий. Печатается медиана мс/кадр, строка дописывается в `-csv`.
Режимы: `raster_|rt_` × `direct, shadows, stochastic, stoch_dn` (denoise 0.6), `apt2`, а также `raycast`, `pathtrace` и
`irrmap` (только с `-irrmap_load`). Первый режим 3 с прогревает GPU. Другие опции: `-width -height -lvtree 0|1 -validate 1 -gpu_id N`.

## Ловушки

- Сгенерированные файлы нельзя копировать через `cp -a`: сохраняется старый mtime, `make` не пересобирает `hydra`, бинарник
  получается с кодом другого варианта и чужим заголовком (несовпадение ABI: чёрные картинки, падения).
  `prepare_variant.sh` делает `touch`.
- Шейдеры грузятся из `./deffered/shaders_generated[_swrt]` относительно текущей папки, поэтому бинарник запускается из папки варианта.
- Если в конфиге нет `nonConstantData`, compact ничего не объединяет.

## Что можно расширить, если эффект подтвердится

- Объединять векторы любых типов одной append-группы через view на одном binding'е, выравнивая смещение части на размер
  её типа. Сейчас объединяются только одинаковые типы (1) или 4-байтовые скаляры (2). В PathTraceMega из 16 буферов
  8 — read-only векторы структур (`Material`, `LightSource`, `InstInfo`, `KdTreeNode`, `PackedVertex2`, `float4x4`,
  `float4`, `uint4`); с таким расширением осталось бы около 7.
- Векторы композиции (`m_pAccelStruct_m_*`, BVH в swrt) отсекаются условием `!member.hasPrefix` в
  `MakeCompactBufferGroups` (`compact_ds.cpp`), хотя `m_indices`, `m_primIndices`, `m_bvhOffsets` (все `uint`, группа `bvh`)
  можно объединить. Ускоряются как раз ядра, упирающиеся в обход BVH, поэтому это выглядит самым перспективным.
