#version 450

layout(set = 0, binding = 0) uniform SceneData {
    mat4 viewProjection;
    vec4 cameraPosition;
    vec4 ambient;
    vec4 directionalDirection;
    vec4 directionalColor;
    ivec4 lightCounts;
    mat4 lightViewProjection;
    mat4 spotViewProjection;
} scene;

struct PointLight {
    vec4 position;
    vec4 colorIntensity;
};

layout(set = 0, binding = 1) readonly buffer PointLights {
    PointLight lights[];
} pointLights;

struct SpotLight {
    vec4 position;
    vec4 direction;
    vec4 colorIntensity;
    vec4 angles;
};

layout(set = 0, binding = 2) readonly buffer SpotLights {
    SpotLight lights[];
} spotLights;

layout(set = 1, binding = 0) uniform ModelData {
    mat4 model;
    mat4 normalMatrix;
    vec4 specular;
} modelData;

layout(set = 0, binding = 3) uniform sampler2DShadow directionalShadowMap;
layout(set = 0, binding = 4) uniform sampler2DShadow spotShadowMap;

layout(set = 1, binding = 1) uniform sampler2D albedoMap;
layout(set = 1, binding = 2) uniform sampler2D specularMap;
layout(set = 1, binding = 3) uniform sampler2D emissiveMap;

layout(push_constant) uniform SamplingPush {
    float time;
    int enabled;
    float uvScale;
    float pulse;
} sampling;

layout(location = 0) in vec3 fragWorldPos;
layout(location = 1) in vec3 fragWorldNormal;
layout(location = 2) in vec2 fragUv;

layout(location = 0) out vec4 outColor;

vec3 sampleAlbedo()
{
    vec3 albedo = texture(albedoMap, fragUv).rgb;
    if (sampling.enabled == 0) {
        return albedo;
    }

    vec2 scrollingUv = fragUv * sampling.uvScale + vec2(sampling.time * 0.13, -sampling.time * 0.07);
    vec3 second = texture(albedoMap, scrollingUv).rgb;
    float blend = 0.5 + 0.5 * sin(sampling.time * sampling.pulse);
    albedo = mix(albedo, second, blend);

    float shift = sampling.time * sampling.pulse;
    vec3 modulation = vec3(
        0.45 + 0.55 * sin(shift),
        0.45 + 0.55 * sin(shift + 2.094395),
        0.45 + 0.55 * sin(shift + 4.188790));
    return albedo * modulation;
}

vec3 blinnPhong(vec3 normal, vec3 viewDir, vec3 lightDir, vec3 lightRgb, float attenuation, vec3 albedo, vec3 specularRgb, float shininess)
{
    float ndotl = max(dot(normal, lightDir), 0.0);
    vec3 diffuse = albedo * ndotl;

    vec3 specular = vec3(0.0);
    if (ndotl > 0.0) {
        vec3 halfDir = normalize(lightDir + viewDir);
        float ndoth = max(dot(normal, halfDir), 0.0);
        specular = specularRgb * pow(ndoth, shininess);
    }

    return (diffuse + specular) * lightRgb * attenuation;
}

float shadowVisibility(sampler2DShadow shadowMap, mat4 lightViewProjection)
{
    vec4 clip = lightViewProjection * vec4(fragWorldPos, 1.0);
    if (clip.w <= 0.0) {
        return 1.0;
    }

    vec3 ndc = clip.xyz / clip.w;
    vec2 uv = ndc.xy * 0.5 + 0.5;
    if (uv.x < 0.0 || uv.x > 1.0 || uv.y < 0.0 || uv.y > 1.0 || ndc.z < 0.0 || ndc.z > 1.0) {
        return 1.0;
    }

    // Hardware 2x2 PCF from the comparison sampler, plus a small extra kernel.
    float visibility = 0.0;
    const float texel = 1.0 / 2048.0;
    for (int y = -1; y <= 1; ++y) {
        for (int x = -1; x <= 1; ++x) {
            visibility += texture(shadowMap, vec3(uv + vec2(float(x), float(y)) * texel, ndc.z));
        }
    }
    return visibility / 9.0;
}

void main()
{
    vec3 normal = normalize(fragWorldNormal);
    vec3 viewDir = normalize(scene.cameraPosition.xyz - fragWorldPos);
    vec3 albedo = sampleAlbedo();
    vec3 specularRgb = modelData.specular.rgb * texture(specularMap, fragUv).rgb;
    float shininess = modelData.specular.a;

    vec3 color = albedo * scene.ambient.rgb * scene.ambient.a;

    vec3 travelDir = scene.directionalDirection.xyz;
    if (dot(travelDir, travelDir) > 0.0) {
        vec3 lightDir = normalize(-travelDir);
        vec3 lightRgb = scene.directionalColor.rgb * scene.directionalColor.a;
        float visibility = shadowVisibility(directionalShadowMap, scene.lightViewProjection);
        color += blinnPhong(normal, viewDir, lightDir, lightRgb, visibility, albedo, specularRgb, shininess);
    }

    for (int i = 0; i < scene.lightCounts.x; ++i) {
        vec3 toLight = pointLights.lights[i].position.xyz - fragWorldPos;
        float dist2 = max(dot(toLight, toLight), 0.0001);
        vec3 lightDir = toLight * inversesqrt(dist2);
        vec4 packed = pointLights.lights[i].colorIntensity;
        color += blinnPhong(normal, viewDir, lightDir, packed.rgb * packed.a, 1.0 / dist2, albedo, specularRgb, shininess);
    }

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
        float visibility = 1.0;
        if (i == 0) {
            visibility = shadowVisibility(spotShadowMap, scene.spotViewProjection);
        }
        color += blinnPhong(normal, viewDir, lightDir, packed.rgb * packed.a, visibility * spotFactor / dist2, albedo, specularRgb, shininess);
    }

    color += texture(emissiveMap, fragUv).rgb;
    outColor = vec4(color, 1.0);
}
