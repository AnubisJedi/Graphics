## Plan Lab 2

Дескриптор в Vulkan — это запись, которая говорит шейдеру, из какого буфера читать данные. Сами числа (матрицы, цвета, источники) лежат в буферах на GPU. Дескриптор только связывает слот шейдера с конкретным буфером.

# Базовое задание

- Камера: позиция, рыскание, тангаж, угол обзора. Мышью (левая кнопка) крутится обзор, WASD двигает, Q и E опускают и поднимают.
- Один направленный источник: направление, цвет, интенсивность.
- Рассеянный свет: цвет и интенсивность.
- Материал сферы по Блинну–Фонгу: альбедо, цвет блика, коэффициент блика. Позиция, поворот и масштаб сферы тоже в интерфейсе.
- Расчёт освещения во фрагментном шейдере, позиция и нормаль в мировых координатах.

Дополнительное 1. Два набора дескрипторов. Сцена (`set 0`): uniform с матрицей view-projection, позицией камеры, ambient и направленным светом, плюс storage-буферы точечных и прожекторных источников. Модель (`set 1`): матрица, матрица нормалей, альбедо и блик. Этим пользуются и сфера, и пол.

Дополнительное 2. Точечные источники из storage-буфера, затухание `1/d²`, добавление, удаление и правка позиции, цвета и интенсивности.

Дополнительное 3. Прожекторы из storage-буфера, то же затухание, внутренний и внешний угол, мягкий край, если внешний угол больше внутреннего. Добавление и удаление тоже есть.

Дополнительное 4 (на 5). Флажок Show light gizmos. У точечных и прожекторных источников цветные сферы постоянного цвета, без Блинна–Фонга. У прожектора ещё белый конус из линий: направление и угол.

Сверх задания на сцене есть пол. Шейдеры маркеров: `shaders/unlit.vert` и `shaders/unlit.frag`. Освещаемые объекты: `shaders/sphere.vert` и `shaders/sphere.frag`.

В лабораторной таких набора два по смыслу, а живых наборов три: один общий для сцены и по одному на сферу и на пол.

## Где это в коде

Объявление слотов в шейдерах:

```6:20:shaders/sphere.vert
layout(set = 0, binding = 0) uniform SceneData {
    mat4 viewProjection;
    vec4 cameraPosition;
    vec4 ambient;
    vec4 directionalDirection;
    vec4 directionalColor;
    ivec4 lightCounts;
} scene;

layout(set = 1, binding = 0) uniform ModelData {
    mat4 model;
    mat4 normalMatrix;
    vec4 albedo;
    vec4 specular;
} modelData;
```

Во фрагментном шейдере к тому же `set = 0` добавлены массивы источников: `binding = 1` — точечные, `binding = 2` — прожекторы (`shaders/sphere.frag`).

Создание этих слотов и привязка буферов — функция `createDescriptors()` в `source/application.cpp`, примерно строки 557–677. Перед отрисовкой наборы подключаются в `render()`:

```1430:1437:source/application.cpp
	vkCmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_GRAPHICS, litPipeline);
	VkDescriptorSet sphereSets[] = {sceneSet, sphereSet};
	vkCmdBindDescriptorSets(commandBuffer, VK_PIPELINE_BIND_POINT_GRAPHICS, litPipelineLayout, 0, 2, sphereSets, 0, nullptr);
	drawIndexed(commandBuffer, sphereMesh);

	VkDescriptorSet floorSets[] = {sceneSet, floorSet};
	vkCmdBindDescriptorSets(commandBuffer, VK_PIPELINE_BIND_POINT_GRAPHICS, litPipelineLayout, 0, 2, floorSets, 0, nullptr);
	drawIndexed(commandBuffer, floorMesh);
```

Маркеры источников дескрипторами не пользуются: цвет и матрица у них идут через push constants в `unlit.vert` / `unlit.frag`.

## Что делает каждый набор

**Set 0, сцена, один на всю картинку.** Его читают и сфера, и пол.

| Слот | Тип | Что лежит |
|---|---|---|
| binding 0 | uniform | `SceneUniform`: view-projection, позиция камеры, ambient, направление и цвет направленного света, число точечных и прожекторных источников |
| binding 1 | storage | массив точечных источников |
| binding 2 | storage | массив прожекторов |

Uniform — один фиксированный блок структуры. Storage — массив неизвестной шейдеру длины: сколько источников добавили в ImGui, столько и записали в буфер, а длину шейдер берёт из `lightCounts`.

**Set 1, модель.** Макет тот же (`modelSetLayout`), но наборов два: `sphereSet` и `floorSet`. У каждого свой буфер `ModelUniform`: матрица объекта, матрица нормалей, альбедо и блик. Поэтому при смене объекта меняется только второй набор, а камера и свет остаются.

Каждый кадр CPU переписывает эти буферы в `render()` (`upload` / `writeModelUniform`). Дескрипторы при этом заново не создаются: они уже указывают на те же буферы, шейдер просто видит новые числа.

На защите достаточно рассказать один кадр: интерфейс меняет параметры, CPU собирает из них матрицы и источники, кладёт их в буферы, шейдер для каждого пикселя сферы и пола считает Блинна–Фонга. Маркеры источников рисуются отдельно, постоянным цветом.

Вариант 5 — сфера. Сетка 10 сегментов на 9 колец даёт ровно `(10 + 1) × (9 + 1) = 110` вершин.

## Что происходит за кадр

Цикл в `source/main.cpp`: пока окно открыто, вызываются `application::update` и `application::render`.

`update` читает мышь и клавиши и рисует окно ImGui. Левая кнопка меняет рыскание и тангаж, WASD двигает камеру, Q и E — вниз и вверх. Там же слайдеры камеры, ambient, направленного света, материала сферы и списки точечных и прожекторных источников.

`render` из этих чисел собирает данные для GPU и записывает команды отрисовки:

1. Из позиции и углов камеры получается направление взгляда, из него — матрица вида `lookAt` и матрица проекции `perspective`. Их произведение — **view-projection**: оно переводит точку из мира на экран.
2. Эта матрица, позиция камеры, ambient, направленный свет и количество источников записываются в uniform сцены.
3. Массивы точечных и прожекторных источников записываются в storage-буферы.
4. Для сферы и пола отдельно записываются матрица объекта, матрица нормалей и материал.
5. Рисуется сфера, потом пол. Оба раза один и тот же набор сцены, но свой набор модели.
6. Если включены маркеры, источники рисуются маленькими сферами и белыми конусами уже другим шейдером.

## Термины

**Вершина** — точка сетки. У неё два атрибута: позиция и нормаль. **Нормаль** — вектор, перпендикулярный поверхности. По ней считается, насколько грань повёрнута к свету.

**Мировые координаты** — общее пространство сцены. Свет и камера заданы в нём, поэтому поворот сферы не поворачивает источники.

**Модельная матрица** — перенос, поворот и масштаб объекта. **Матрица нормалей** — обратная транспонированная верхняя часть модельной матрицы. После неравномерного масштаба обычная матрица объекта нормаль перекашивает, эта — оставляет её перпендикулярной поверхности.

**View** ставит камеру в начало координат и разворачивает мир по направлению взгляда. **Projection** задаёт перспективу и угол обзора. В шейдер уходит уже их произведение.

**Uniform buffer** — один блок фиксированного размера: сцена или материал одного объекта. **Storage buffer** — массив. В шейдере он объявлен как `lights[]` без длины, длина приходит отдельно в `lightCounts`. Размер буфера на стороне CPU ограничен 32 источниками, в шейдере этого числа нет — это как раз требование задания.

**Дескриптор** связывает слот шейдера с буфером. **Набор дескрипторов** — группа таких слотов.

- Set 0, сцена, один на кадр: uniform сцены и два storage-буфера источников.
- Set 1, модель: uniform с матрицами и материалом. Наборов два, `sphereSet` и `floorSet`, макет у них общий.

**Вершинный шейдер** считает положение вершины на экране и передаёт во фрагментный мировую позицию и мировую нормаль. **Фрагментный шейдер** считает цвет пикселя.

**Блинн–Фонг** для одного источника:

- `L` — направление на свет, `V` — на камеру, `N` — нормаль, `H = normalize(L + V)`.
- Диффузная часть: альбедо × `max(N·L, 0)`.
- Блик: цвет блика × `(N·H)^коэффициент`, и только если грань смотрит на свет.
- Итог умножается на цвет источника, его интенсивность и затухание.

Ambient прибавляется один раз: альбедо × цвет ambient × интенсивность. Он не зависит от направления.

**Затухание** `1/d²` — яркость падает как единица на квадрат расстояния до источника. У направленного света его нет: лучи параллельны, источник бесконечно далеко.

**Прожектор.** Направление источника сравнивается с направлением на точку. Внутренний угол — полностью освещённый конус, внешний — граница. Между ними яркость линейно спадает. Если углы равны, край резкий.

**Push constants** — маленький блок, который передаётся в команду отрисовки без отдельного буфера. Ими пользуются только маркеры: матрица и постоянный цвет.

## Пункты задания в коде

**Сфера варианта и процедурные нормали.** Позиция на единичной сфере считается из углов, и та же тройка чисел записывается в нормаль: у сферы нормаль совпадает с направлением из центра.

```504:522:source/application.cpp
	for (uint32_t ring = 0; ring <= rings; ++ring) {
		const float v = static_cast<float>(ring) / static_cast<float>(rings);
		const float phi = v * kPi;

		for (uint32_t segment = 0; segment <= segments; ++segment) {
			const float u = static_cast<float>(segment) / static_cast<float>(segments);
			const float theta = u * 2.0f * kPi;
			const float x = std::sin(phi) * std::cos(theta);
			const float y = std::cos(phi);
			const float z = std::sin(phi) * std::sin(theta);

			Vertex vertex{};
			vertex.position[0] = x;
			vertex.position[1] = y;
			vertex.position[2] = z;
			vertex.normal[0] = x;
			vertex.normal[1] = y;
			vertex.normal[2] = z;
```

Пол добавлен сверх задания. У его четырёх вершин нормаль `(0, 1, 0)`.

**Камера.** Направление из рыскания и тангажа, затем вид и проекция. Угол обзора входит в `perspective`.

```374:380:source/application.cpp
Vec3 cameraForward()
{
	const float cp = std::cos(cameraPitch);
	const float sp = std::sin(cameraPitch);
	const float cy = std::cos(cameraYaw);
	const float sy = std::sin(cameraYaw);
	return {sy * cp, sp, -cy * cp};
}
```

```1336:1339:source/application.cpp
	const Vec3 eye = vec3(cameraPosition[0], cameraPosition[1], cameraPosition[2]);
	const Mat4 view = lookAt(eye, add(eye, cameraForward()), vec3(0.0f, 1.0f, 0.0f));
	const Mat4 projection = perspective(radians(cameraFov), aspect, 0.1f, 100.0f);
	const Mat4 viewProjection = multiply(projection, view);
```

В интерфейсе это блок Camera: позиция, Yaw, Pitch, Field of view. Строки 1224–1228 в `application.cpp`.

**Базовый свет и материал.** Направленный источник, ambient и материал сферы лежат в том же окне: блоки Ambient, Directional light и Sphere. Цвет и интенсивность упакованы в один `vec4`: rgb — цвет, `a` — интенсивность. Направление в шейдер уходит как направление распространения луча, поэтому перед расчётом оно берётся с минусом: свет падает против этого вектора.

**Мировые позиция и нормаль** считаются в вершинном шейдере, чтобы освещение не ехало вместе с поворотом сферы:

```25:32:shaders/sphere.vert
void main()
{
    vec4 worldPosition = modelData.model * vec4(inPosition, 1.0);
    fragWorldPos = worldPosition.xyz;
    fragWorldNormal = mat3(modelData.normalMatrix) * inNormal;
    gl_Position = scene.viewProjection * worldPosition;
}
```

**Блинн–Фонг, общий для всех источников**, во фрагментном шейдере:

```44:66:shaders/sphere.frag
vec3 blinnPhong(vec3 normal, vec3 viewDir, vec3 lightDir, vec3 lightRgb, float attenuation)
{
    float ndotl = max(dot(normal, lightDir), 0.0);
    vec3 diffuse = modelData.albedo.rgb * ndotl;

    vec3 specular = vec3(0.0);
    if (ndotl > 0.0) {
        vec3 halfDir = normalize(lightDir + viewDir);
        float ndoth = max(dot(normal, halfDir), 0.0);
        specular = modelData.specular.rgb * pow(ndoth, modelData.specular.a);
    }

    return (diffuse + specular) * lightRgb * attenuation;
}

void main()
{
    vec3 normal = normalize(fragWorldNormal);
    vec3 viewDir = normalize(scene.cameraPosition.xyz - fragWorldPos);
    vec3 color = modelData.albedo.rgb * scene.ambient.rgb * scene.ambient.a;
```

Направленный свет вызывает эту же функцию с затуханием `1.0`. Коэффициент блика лежит в `modelData.specular.a`, в интерфейсе это Shininess.

**Доп. 1, два набора дескрипторов.** Макеты создаются в `createDescriptors()`: у сцены три слота, у модели один.

```561:575:source/application.cpp
	VkDescriptorSetLayoutBinding sceneBindings[3]{};
	sceneBindings[0].binding = 0;
	sceneBindings[0].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
	// ...
	sceneBindings[1].binding = 1;
	sceneBindings[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
	// ...
	sceneBindings[2].binding = 2;
	sceneBindings[2].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
```

Перед сферой привязываются `sceneSet` и `sphereSet`, перед полом — тот же `sceneSet` и `floorSet` (строки 1431–1437). Свет и камера общие, материал и матрица у каждого объекта свои.

**Доп. 2, точечные источники.** В шейдере массив без размера:

```12:19:shaders/sphere.frag
struct PointLight {
    vec4 position;
    vec4 colorIntensity;
};

layout(set = 0, binding = 1) readonly buffer PointLights {
    PointLight lights[];
} pointLights;
```

Цикл идёт до `scene.lightCounts.x`. Затухание — `1.0 / dist2`, где `dist2` — квадрат расстояния:

```73:78:shaders/sphere.frag
    for (int i = 0; i < scene.lightCounts.x; ++i) {
        vec3 toLight = pointLights.lights[i].position.xyz - fragWorldPos;
        float dist2 = max(dot(toLight, toLight), 0.0001);
        vec3 lightDir = toLight * inversesqrt(dist2);
        vec4 packed = pointLights.lights[i].colorIntensity;
        color += blinnPhong(normal, viewDir, lightDir, packed.rgb * packed.a, 1.0 / dist2);
```

В интерфейсе кнопки Add point light и Remove, плюс позиция, цвет и интенсивность (строки 1253–1281).

**Доп. 3, прожекторы.** Тот же Блинн–Фонг и `1/d²`, сверху множитель края. `angles.x` и `angles.y` — косинусы внутреннего и внешнего углов, их записывает CPU в `render()`. Чем ближе направление на точку к оси прожектора, тем больше `theta`. Между косинусами яркость плавно падает от 1 до 0.

```81:100:shaders/sphere.frag
    for (int i = 0; i < scene.lightCounts.y; ++i) {
        vec3 toLight = spotLights.lights[i].position.xyz - fragWorldPos;
        float dist2 = max(dot(toLight, toLight), 0.0001);
        vec3 lightDir = toLight * inversesqrt(dist2);
        vec3 spotDir = normalize(spotLights.lights[i].direction.xyz);
        float theta = dot(-lightDir, spotDir);
        float innerCos = spotLights.lights[i].angles.x;
        float outerCos = spotLights.lights[i].angles.y;
        float epsilon = innerCos - outerCos;
        float spotFactor;
        if (epsilon > 0.0001) {
            spotFactor = clamp((theta - outerCos) / epsilon, 0.0, 1.0);
        } else {
            spotFactor = theta >= innerCos ? 1.0 : 0.0;
        }
        vec4 packed = spotLights.lights[i].colorIntensity;
        color += blinnPhong(normal, viewDir, lightDir, packed.rgb * packed.a, spotFactor / dist2);
```

В интерфейсе у прожектора дополнительно Direction, Inner angle и Outer angle. Если внешний угол выставили меньше внутреннего, он подравнивается до внутреннего.

**Доп. 4, маркеры.** Флажок Show light gizmos. Маленькая сфера цвета источника рисуется через `drawUnlitSphere`: в шейдер уходит готовый цвет, Блинн–Фонг не вызывается.

```10:13:shaders/unlit.frag
void main()
{
    outColor = pc.color;
}
```

Конус прожектора — белые отрезки. `buildSpotCones` ставит окружность на расстоянии `coneLength` с радиусом `tan(внешний угол) * coneLength` и соединяет её с позицией источника. Рисуется это отдельным конвейером линий, цвет в push constants белый.