#version 450

layout(location = 0) in vec3 inPosition;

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

layout(set = 1, binding = 0) uniform ModelData {
    mat4 model;
    mat4 normalMatrix;
    vec4 specular;
} modelData;

layout(push_constant) uniform ShadowPush {
    int lightIndex;
} push;

void main()
{
    mat4 lightMatrix = push.lightIndex == 0 ? scene.lightViewProjection : scene.spotViewProjection;
    gl_Position = lightMatrix * modelData.model * vec4(inPosition, 1.0);
}
