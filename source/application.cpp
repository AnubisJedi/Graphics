#include "application.hpp"

#include <imgui.h>

#include <vulkan/vulkan.h>
#include <vk_mem_alloc.h>

#include <stb_image.h>

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

#if defined(__APPLE__)
#include <mach-o/dyld.h>
#endif

namespace application {

namespace {

constexpr float kPi = 3.14159265359f;
constexpr uint32_t kMaxPointLights = 32;
constexpr uint32_t kMaxSpotLights = 32;
constexpr uint32_t kMaxLineVertices = 4096;

struct Vec3 {
	float x;
	float y;
	float z;
};

struct Vertex {
	float position[3];
	float normal[3];
	float uv[2];
};

struct LineVertex {
	float position[3];
	float pad;
};

struct Mat4 {
	float data[16]{};
};

struct SceneUniform {
	float viewProjection[16];
	float cameraPosition[4];
	float ambient[4];
	float directionalDirection[4];
	float directionalColor[4];
	int32_t lightCounts[4];
	float lightViewProjection[16];
	float spotViewProjection[16];
};

struct GpuPointLight {
	float position[4];
	float colorIntensity[4];
};

struct GpuSpotLight {
	float position[4];
	float direction[4];
	float colorIntensity[4];
	float angles[4];
};

struct ModelUniform {
	float model[16];
	float normalMatrix[16];
	float specular[4];
};

struct SamplingPush {
	float time;
	int32_t enabled;
	float uvScale;
	float pulse;
};

struct PushConstants {
	float mvp[16];
	float color[4];
};

struct ShadowPush {
	int32_t lightIndex;
	int32_t padding[3];
};

struct PointLight {
	float position[3];
	float color[3];
	float intensity;
};

struct SpotLight {
	float position[3];
	float direction[3];
	float color[3];
	float intensity;
	float innerAngle;
	float outerAngle;
};

struct Buffer {
	VkBuffer buffer = VK_NULL_HANDLE;
	VmaAllocation allocation = VK_NULL_HANDLE;
	void* mapped = nullptr;
};

struct Mesh {
	Buffer vertices;
	Buffer indices;
	uint32_t indexCount = 0;
};

struct GpuTexture {
	VkImage image = VK_NULL_HANDLE;
	VmaAllocation allocation = VK_NULL_HANDLE;
	VkImageView view = VK_NULL_HANDLE;
};

enum class MeshId {
	Sphere,
	Floor,
	Wall,
	Cube,
};

struct Material {
	const char* name;
	const char* albedo;
	const char* specular;
	const char* emissive;
	int albedoIndex = 0;
	int specularIndex = 0;
	int emissiveIndex = 0;
	VkDescriptorSet set = VK_NULL_HANDLE;
};

struct SceneObject {
	const char* name;
	MeshId mesh;
	float position[3];
	float rotation[3];
	float scale[3];
	int material = 0;
	int fancy = 0;
	float specular[3];
	float shininess = 32.0f;
};

static_assert(sizeof(SceneUniform) == 272, "SceneUniform must match std140");
static_assert(sizeof(ShadowPush) == 16, "ShadowPush size");
static_assert(sizeof(GpuPointLight) == 32, "GpuPointLight must match std430");
static_assert(sizeof(GpuSpotLight) == 64, "GpuSpotLight must match std430");
static_assert(sizeof(ModelUniform) == 144, "ModelUniform must match std140");
static_assert(sizeof(SamplingPush) == 16, "SamplingPush size");
static_assert(sizeof(PushConstants) == 80, "PushConstants size");

VkPipeline litPipeline = VK_NULL_HANDLE;
VkPipeline shadowPipeline = VK_NULL_HANDLE;
VkPipeline unlitMeshPipeline = VK_NULL_HANDLE;
VkPipeline unlitLinePipeline = VK_NULL_HANDLE;
VkPipelineLayout litPipelineLayout = VK_NULL_HANDLE;
VkPipelineLayout shadowPipelineLayout = VK_NULL_HANDLE;
VkPipelineLayout unlitPipelineLayout = VK_NULL_HANDLE;

VkDescriptorSetLayout sceneSetLayout = VK_NULL_HANDLE;
VkDescriptorSetLayout modelSetLayout = VK_NULL_HANDLE;
VkDescriptorPool descriptorPool = VK_NULL_HANDLE;
VkDescriptorSet sceneSet = VK_NULL_HANDLE;
VkSampler textureSampler = VK_NULL_HANDLE;
VkSampler shadowSampler = VK_NULL_HANDLE;

VkShaderModule sphereVertexShader = VK_NULL_HANDLE;
VkShaderModule sphereFragmentShader = VK_NULL_HANDLE;
VkShaderModule shadowVertexShader = VK_NULL_HANDLE;
VkShaderModule unlitVertexShader = VK_NULL_HANDLE;
VkShaderModule unlitFragmentShader = VK_NULL_HANDLE;

VkCommandPool uploadPool = VK_NULL_HANDLE;
VkCommandBuffer uploadCmd = VK_NULL_HANDLE;

Buffer sceneBuffer;
Buffer pointLightBuffer;
Buffer spotLightBuffer;
Buffer modelBuffer;
Buffer lineBuffer;
VkDeviceSize modelStride = 0;

Mesh sphereMesh;
Mesh floorMesh;
Mesh wallMesh;
Mesh cubeMesh;

std::vector<GpuTexture> textures;
std::vector<std::string> textureKeys;
std::vector<Buffer> pendingStaging;
std::vector<Material> materials;
std::vector<SceneObject> objects;

float cameraPosition[3] = {0.35f, 1.45f, 6.4f};
float cameraYaw = 0.0f;
float cameraPitch = -0.2f;
float cameraFov = 60.0f;

float ambientColor[3] = {1.0f, 1.0f, 1.0f};
float ambientIntensity = 0.06f;

float directionalDirection[3] = {-0.35f, -1.0f, -0.25f};
float directionalColor[3] = {1.0f, 0.98f, 0.95f};
float directionalIntensity = 0.7f;

float fancyUvScale = 3.0f;
float fancyPulse = 1.4f;
float elapsedTime = 0.0f;

std::vector<PointLight> pointLights;
std::vector<SpotLight> spotLights;

constexpr uint32_t kShadowMapSize = 2048;

struct ShadowTarget {
	VkImage image = VK_NULL_HANDLE;
	VmaAllocation allocation = VK_NULL_HANDLE;
	VkImageView view = VK_NULL_HANDLE;
	VkImageLayout layout = VK_IMAGE_LAYOUT_UNDEFINED;
};

ShadowTarget directionalShadow;
ShadowTarget spotShadow;
VkFormat shadowFormat = VK_FORMAT_UNDEFINED;

float shadowOrthoExtent = 18.0f;
float shadowDepthBias = 2.0f;
float shadowDepthSlope = 2.5f;

bool showLightGizmos = true;
bool mouseLooking = false;
double lastMouseX = 0.0;
double lastMouseY = 0.0;
double lastTime = 0.0;

Vec3 vec3(float x, float y, float z)
{
	return {x, y, z};
}

Vec3 add(Vec3 a, Vec3 b)
{
	return {a.x + b.x, a.y + b.y, a.z + b.z};
}

Vec3 sub(Vec3 a, Vec3 b)
{
	return {a.x - b.x, a.y - b.y, a.z - b.z};
}

Vec3 mul(Vec3 v, float s)
{
	return {v.x * s, v.y * s, v.z * s};
}

float dot(Vec3 a, Vec3 b)
{
	return a.x * b.x + a.y * b.y + a.z * b.z;
}

float length(Vec3 v)
{
	return std::sqrt(dot(v, v));
}

Vec3 cross(Vec3 a, Vec3 b)
{
	return {
		a.y * b.z - a.z * b.y,
		a.z * b.x - a.x * b.z,
		a.x * b.y - a.y * b.x,
	};
}

Vec3 normalize(Vec3 v)
{
	const float len = length(v);
	if (len < 1.0e-6f) {
		return {0.0f, 1.0f, 0.0f};
	}
	return mul(v, 1.0f / len);
}

Mat4 identity()
{
	Mat4 result{};
	result.data[0] = 1.0f;
	result.data[5] = 1.0f;
	result.data[10] = 1.0f;
	result.data[15] = 1.0f;
	return result;
}

Mat4 multiply(const Mat4& a, const Mat4& b)
{
	Mat4 result{};
	for (int column = 0; column < 4; ++column) {
		for (int row = 0; row < 4; ++row) {
			result.data[column * 4 + row] =
				a.data[0 * 4 + row] * b.data[column * 4 + 0] +
				a.data[1 * 4 + row] * b.data[column * 4 + 1] +
				a.data[2 * 4 + row] * b.data[column * 4 + 2] +
				a.data[3 * 4 + row] * b.data[column * 4 + 3];
		}
	}
	return result;
}

Mat4 translation(float x, float y, float z)
{
	Mat4 result = identity();
	result.data[12] = x;
	result.data[13] = y;
	result.data[14] = z;
	return result;
}

Mat4 scaling(float scale)
{
	Mat4 result = identity();
	result.data[0] = scale;
	result.data[5] = scale;
	result.data[10] = scale;
	return result;
}

Mat4 scaling3(float x, float y, float z)
{
	Mat4 result = identity();
	result.data[0] = x;
	result.data[5] = y;
	result.data[10] = z;
	return result;
}

Mat4 rotationX(float angle)
{
	Mat4 result = identity();
	const float c = std::cos(angle);
	const float s = std::sin(angle);
	result.data[5] = c;
	result.data[6] = s;
	result.data[9] = -s;
	result.data[10] = c;
	return result;
}

Mat4 rotationY(float angle)
{
	Mat4 result = identity();
	const float c = std::cos(angle);
	const float s = std::sin(angle);
	result.data[0] = c;
	result.data[2] = -s;
	result.data[8] = s;
	result.data[10] = c;
	return result;
}

Mat4 rotationZ(float angle)
{
	Mat4 result = identity();
	const float c = std::cos(angle);
	const float s = std::sin(angle);
	result.data[0] = c;
	result.data[1] = s;
	result.data[4] = -s;
	result.data[5] = c;
	return result;
}

Mat4 ortho(float left, float right, float bottom, float top, float nearPlane, float farPlane)
{
	Mat4 result = identity();
	result.data[0] = 2.0f / (right - left);
	result.data[5] = 2.0f / (top - bottom);
	result.data[10] = -1.0f / (farPlane - nearPlane);
	result.data[12] = -(right + left) / (right - left);
	result.data[13] = -(top + bottom) / (top - bottom);
	result.data[14] = -nearPlane / (farPlane - nearPlane);
	return result;
}

Mat4 perspective(float fov, float aspect, float nearPlane, float farPlane)
{
	Mat4 result{};
	const float f = 1.0f / std::tan(fov * 0.5f);
	result.data[0] = f / aspect;
	result.data[5] = -f;
	result.data[10] = farPlane / (nearPlane - farPlane);
	result.data[11] = -1.0f;
	result.data[14] = (farPlane * nearPlane) / (nearPlane - farPlane);
	return result;
}

Mat4 lookAt(Vec3 eye, Vec3 center, Vec3 up)
{
	const Vec3 f = normalize(sub(center, eye));
	const Vec3 s = normalize(cross(f, up));
	const Vec3 u = cross(s, f);

	Mat4 result = identity();
	result.data[0] = s.x;
	result.data[1] = u.x;
	result.data[2] = -f.x;
	result.data[4] = s.y;
	result.data[5] = u.y;
	result.data[6] = -f.y;
	result.data[8] = s.z;
	result.data[9] = u.z;
	result.data[10] = -f.z;
	result.data[12] = -dot(s, eye);
	result.data[13] = -dot(u, eye);
	result.data[14] = dot(f, eye);
	return result;
}

Mat4 normalMatrix(const Mat4& model)
{
	const float m00 = model.data[0];
	const float m10 = model.data[1];
	const float m20 = model.data[2];
	const float m01 = model.data[4];
	const float m11 = model.data[5];
	const float m21 = model.data[6];
	const float m02 = model.data[8];
	const float m12 = model.data[9];
	const float m22 = model.data[10];

	const float c00 = m11 * m22 - m12 * m21;
	const float c01 = m12 * m20 - m10 * m22;
	const float c02 = m10 * m21 - m11 * m20;
	const float c10 = m02 * m21 - m01 * m22;
	const float c11 = m00 * m22 - m02 * m20;
	const float c12 = m01 * m20 - m00 * m21;
	const float c20 = m01 * m12 - m02 * m11;
	const float c21 = m02 * m10 - m00 * m12;
	const float c22 = m00 * m11 - m01 * m10;

	const float det = m00 * c00 + m01 * c01 + m02 * c02;
	const float invDet = 1.0f / det;

	Mat4 result = identity();
	result.data[0] = c00 * invDet;
	result.data[1] = c10 * invDet;
	result.data[2] = c20 * invDet;
	result.data[4] = c01 * invDet;
	result.data[5] = c11 * invDet;
	result.data[6] = c21 * invDet;
	result.data[8] = c02 * invDet;
	result.data[9] = c12 * invDet;
	result.data[10] = c22 * invDet;
	return result;
}

Vec3 cameraForward()
{
	const float cp = std::cos(cameraPitch);
	const float sp = std::sin(cameraPitch);
	const float cy = std::cos(cameraYaw);
	const float sy = std::sin(cameraYaw);
	return {sy * cp, sp, -cy * cp};
}

float radians(float degrees)
{
	return degrees * kPi / 180.0f;
}

std::string resourcePath(const char* relative)
{
	FILE* file = std::fopen(relative, "rb");
	if (file != nullptr) {
		std::fclose(file);
		return relative;
	}

#if defined(__APPLE__)
	char executable[PATH_MAX];
	uint32_t executableSize = sizeof(executable);
	if (_NSGetExecutablePath(executable, &executableSize) == 0) {
		std::string path = executable;
		const std::string::size_type slash = path.find_last_of('/');
		if (slash != std::string::npos) {
			path.resize(slash + 1);
		}
		path += relative;
		return path;
	}
#endif
	return relative;
}

std::vector<uint8_t> readShader(const char* filename)
{
	const std::string path = resourcePath(filename);
	FILE* file = std::fopen(path.c_str(), "rb");
	if (file == nullptr) {
		std::cerr << "Cannot open shader: " << path << '\n';
		return {};
	}

	std::fseek(file, 0, SEEK_END);
	const long size = std::ftell(file);
	std::fseek(file, 0, SEEK_SET);

	if (size <= 0) {
		std::fclose(file);
		return {};
	}

	std::vector<uint8_t> buffer(static_cast<size_t>(size));
	if (std::fread(buffer.data(), 1, buffer.size(), file) != buffer.size()) {
		std::cerr << "Cannot read shader: " << path << '\n';
		buffer.clear();
	}
	std::fclose(file);
	return buffer;
}

VkShaderModule createShaderModule(const char* filename)
{
	const auto code = readShader(filename);
	if (code.empty()) {
		return VK_NULL_HANDLE;
	}

	VkShaderModuleCreateInfo createInfo{};
	createInfo.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO;
	createInfo.codeSize = code.size();
	createInfo.pCode = reinterpret_cast<const uint32_t*>(code.data());

	VkShaderModule shaderModule = VK_NULL_HANDLE;
	if (vkCreateShaderModule(graphics::internal::context.device, &createInfo, nullptr, &shaderModule) != VK_SUCCESS) {
		std::cerr << "Failed to create shader module: " << filename << '\n';
		return VK_NULL_HANDLE;
	}
	return shaderModule;
}

bool createBuffer(VkDeviceSize size, VkBufferUsageFlags usage, Buffer& buffer)
{
	VkBufferCreateInfo info{};
	info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
	info.size = size;
	info.usage = usage;
	info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

	VmaAllocationCreateInfo allocationInfo{};
	allocationInfo.usage = VMA_MEMORY_USAGE_AUTO;
	allocationInfo.flags =
		VMA_ALLOCATION_CREATE_HOST_ACCESS_SEQUENTIAL_WRITE_BIT |
		VMA_ALLOCATION_CREATE_MAPPED_BIT;

	VmaAllocationInfo mapped{};
	if (vmaCreateBuffer(graphics::internal::context.allocator, &info, &allocationInfo,
						&buffer.buffer, &buffer.allocation, &mapped) != VK_SUCCESS) {
		std::cerr << "Failed to create buffer\n";
		return false;
	}

	buffer.mapped = mapped.pMappedData;
	return true;
}

bool createDeviceBuffer(VkDeviceSize size, VkBufferUsageFlags usage, Buffer& buffer)
{
	VkBufferCreateInfo info{};
	info.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO;
	info.size = size;
	info.usage = usage | VK_BUFFER_USAGE_TRANSFER_DST_BIT;
	info.sharingMode = VK_SHARING_MODE_EXCLUSIVE;

	VmaAllocationCreateInfo allocationInfo{};
	allocationInfo.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
	allocationInfo.requiredFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;

	if (vmaCreateBuffer(graphics::internal::context.allocator, &info, &allocationInfo,
						&buffer.buffer, &buffer.allocation, nullptr) != VK_SUCCESS) {
		std::cerr << "Failed to create device-local buffer\n";
		return false;
	}

	buffer.mapped = nullptr;
	return true;
}

void destroyBuffer(Buffer& buffer)
{
	if (buffer.buffer == VK_NULL_HANDLE) {
		return;
	}

	vmaDestroyBuffer(graphics::internal::context.allocator, buffer.buffer, buffer.allocation);
	buffer.buffer = VK_NULL_HANDLE;
	buffer.allocation = VK_NULL_HANDLE;
	buffer.mapped = nullptr;
}

void upload(const Buffer& buffer, const void* data, size_t size)
{
	if (size == 0 || buffer.mapped == nullptr) {
		return;
	}
	std::memcpy(buffer.mapped, data, size);
	vmaFlushAllocation(graphics::internal::context.allocator, buffer.allocation, 0, VK_WHOLE_SIZE);
}

void destroyTexture(GpuTexture& texture)
{
	auto& context = graphics::internal::context;
	if (texture.view != VK_NULL_HANDLE) {
		vkDestroyImageView(context.device, texture.view, nullptr);
		texture.view = VK_NULL_HANDLE;
	}
	if (texture.image != VK_NULL_HANDLE) {
		vmaDestroyImage(context.allocator, texture.image, texture.allocation);
		texture.image = VK_NULL_HANDLE;
		texture.allocation = VK_NULL_HANDLE;
	}
}

void releaseUploadResources()
{
	if (uploadPool != VK_NULL_HANDLE) {
		vkDestroyCommandPool(graphics::internal::context.device, uploadPool, nullptr);
		uploadPool = VK_NULL_HANDLE;
		uploadCmd = VK_NULL_HANDLE;
	}
	for (Buffer& staging : pendingStaging) {
		destroyBuffer(staging);
	}
	pendingStaging.clear();
}

bool beginUploads()
{
	auto& context = graphics::internal::context;
	VkCommandPoolCreateInfo poolInfo{};
	poolInfo.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO;
	poolInfo.flags = VK_COMMAND_POOL_CREATE_TRANSIENT_BIT;
	poolInfo.queueFamilyIndex = context.graphics_queue_index;
	if (vkCreateCommandPool(context.device, &poolInfo, nullptr, &uploadPool) != VK_SUCCESS) {
		std::cerr << "Failed to create upload command pool\n";
		return false;
	}

	VkCommandBufferAllocateInfo allocateInfo{};
	allocateInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO;
	allocateInfo.commandPool = uploadPool;
	allocateInfo.level = VK_COMMAND_BUFFER_LEVEL_PRIMARY;
	allocateInfo.commandBufferCount = 1;
	if (vkAllocateCommandBuffers(context.device, &allocateInfo, &uploadCmd) != VK_SUCCESS) {
		std::cerr << "Failed to allocate upload command buffer\n";
		return false;
	}

	VkCommandBufferBeginInfo beginInfo{};
	beginInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
	beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
	if (vkBeginCommandBuffer(uploadCmd, &beginInfo) != VK_SUCCESS) {
		std::cerr << "Failed to begin upload command buffer\n";
		return false;
	}
	return true;
}

bool submitUploads()
{
	auto& context = graphics::internal::context;
	if (vkEndCommandBuffer(uploadCmd) != VK_SUCCESS) {
		std::cerr << "Failed to end upload command buffer\n";
		return false;
	}

	VkSubmitInfo submitInfo{};
	submitInfo.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO;
	submitInfo.commandBufferCount = 1;
	submitInfo.pCommandBuffers = &uploadCmd;
	if (vkQueueSubmit(context.graphics_queue, 1, &submitInfo, VK_NULL_HANDLE) != VK_SUCCESS) {
		std::cerr << "Failed to submit texture and mesh upload\n";
		return false;
	}
	if (vkQueueWaitIdle(context.graphics_queue) != VK_SUCCESS) {
		std::cerr << "Failed to wait for texture and mesh upload\n";
		return false;
	}

	releaseUploadResources();
	return true;
}

bool uploadDeviceBuffer(const void* data, VkDeviceSize size, VkBufferUsageFlags usage, Buffer& deviceBuffer)
{
	Buffer staging{};
	if (!createBuffer(size, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, staging)) {
		return false;
	}
	upload(staging, data, static_cast<size_t>(size));
	if (!createDeviceBuffer(size, usage, deviceBuffer)) {
		destroyBuffer(staging);
		return false;
	}

	VkBufferCopy region{};
	region.size = size;
	vkCmdCopyBuffer(uploadCmd, staging.buffer, deviceBuffer.buffer, 1, &region);
	pendingStaging.push_back(staging);
	return true;
}

void transitionImage(VkImage image, VkImageLayout oldLayout, VkImageLayout newLayout, VkAccessFlags srcAccess, VkAccessFlags dstAccess, VkPipelineStageFlags srcStage, VkPipelineStageFlags dstStage)
{
	VkImageMemoryBarrier barrier{};
	barrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
	barrier.oldLayout = oldLayout;
	barrier.newLayout = newLayout;
	barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	barrier.image = image;
	barrier.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
	barrier.subresourceRange.levelCount = 1;
	barrier.subresourceRange.layerCount = 1;
	barrier.srcAccessMask = srcAccess;
	barrier.dstAccessMask = dstAccess;
	vkCmdPipelineBarrier(uploadCmd, srcStage, dstStage, 0, 0, nullptr, 0, nullptr, 1, &barrier);
}

int loadTextureFile(const char* relativePath, VkFormat format)
{
	const std::string key = std::string(relativePath) + ":" + std::to_string(static_cast<int>(format));
	for (size_t i = 0; i < textureKeys.size(); ++i) {
		if (textureKeys[i] == key) {
			return static_cast<int>(i);
		}
	}

	const std::string path = resourcePath(relativePath);
	int width = 0;
	int height = 0;
	int channels = 0;
	stbi_uc* pixels = stbi_load(path.c_str(), &width, &height, &channels, 4);
	if (pixels == nullptr || width <= 0 || height <= 0) {
		std::cerr << "Failed to load image: " << path << '\n';
		return -1;
	}

	const VkDeviceSize imageSize = static_cast<VkDeviceSize>(width) * static_cast<VkDeviceSize>(height) * 4;
	Buffer staging{};
	if (!createBuffer(imageSize, VK_BUFFER_USAGE_TRANSFER_SRC_BIT, staging)) {
		stbi_image_free(pixels);
		return -1;
	}
	upload(staging, pixels, static_cast<size_t>(imageSize));
	stbi_image_free(pixels);

	GpuTexture texture{};
	VkImageCreateInfo imageInfo{};
	imageInfo.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
	imageInfo.imageType = VK_IMAGE_TYPE_2D;
	imageInfo.format = format;
	imageInfo.extent.width = static_cast<uint32_t>(width);
	imageInfo.extent.height = static_cast<uint32_t>(height);
	imageInfo.extent.depth = 1;
	imageInfo.mipLevels = 1;
	imageInfo.arrayLayers = 1;
	imageInfo.samples = VK_SAMPLE_COUNT_1_BIT;
	imageInfo.tiling = VK_IMAGE_TILING_OPTIMAL;
	imageInfo.usage = VK_IMAGE_USAGE_TRANSFER_DST_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
	imageInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
	imageInfo.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

	VmaAllocationCreateInfo allocationInfo{};
	allocationInfo.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
	allocationInfo.requiredFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
	if (vmaCreateImage(graphics::internal::context.allocator, &imageInfo, &allocationInfo, &texture.image, &texture.allocation, nullptr) != VK_SUCCESS) {
		std::cerr << "Failed to create image: " << path << '\n';
		destroyBuffer(staging);
		return -1;
	}

	transitionImage(texture.image, VK_IMAGE_LAYOUT_UNDEFINED, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 0, VK_ACCESS_TRANSFER_WRITE_BIT, VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT);

	VkBufferImageCopy region{};
	region.imageSubresource.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
	region.imageSubresource.layerCount = 1;
	region.imageExtent = {imageInfo.extent.width, imageInfo.extent.height, 1};
	vkCmdCopyBufferToImage(uploadCmd, staging.buffer, texture.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, 1, &region);
	transitionImage(texture.image, VK_IMAGE_LAYOUT_TRANSFER_DST_OPTIMAL, VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL, VK_ACCESS_TRANSFER_WRITE_BIT, VK_ACCESS_SHADER_READ_BIT, VK_PIPELINE_STAGE_TRANSFER_BIT, VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT);

	VkImageViewCreateInfo viewInfo{};
	viewInfo.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
	viewInfo.image = texture.image;
	viewInfo.viewType = VK_IMAGE_VIEW_TYPE_2D;
	viewInfo.format = format;
	viewInfo.subresourceRange.aspectMask = VK_IMAGE_ASPECT_COLOR_BIT;
	viewInfo.subresourceRange.levelCount = 1;
	viewInfo.subresourceRange.layerCount = 1;
	if (vkCreateImageView(graphics::internal::context.device, &viewInfo, nullptr, &texture.view) != VK_SUCCESS) {
		std::cerr << "Failed to create image view: " << path << '\n';
		destroyTexture(texture);
		destroyBuffer(staging);
		return -1;
	}

	pendingStaging.push_back(staging);
	textures.push_back(texture);
	textureKeys.push_back(key);
	std::cout << "Loaded texture " << path << " (" << width << "x" << height << ")\n";
	return static_cast<int>(textures.size() - 1);
}

bool createSampler()
{
	VkSamplerCreateInfo info{};
	info.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
	info.magFilter = VK_FILTER_LINEAR;
	info.minFilter = VK_FILTER_LINEAR;
	info.mipmapMode = VK_SAMPLER_MIPMAP_MODE_LINEAR;
	info.addressModeU = VK_SAMPLER_ADDRESS_MODE_REPEAT;
	info.addressModeV = VK_SAMPLER_ADDRESS_MODE_REPEAT;
	info.addressModeW = VK_SAMPLER_ADDRESS_MODE_REPEAT;
	info.maxAnisotropy = 1.0f;
	info.maxLod = 0.0f;
	if (vkCreateSampler(graphics::internal::context.device, &info, nullptr, &textureSampler) != VK_SUCCESS) {
		std::cerr << "Failed to create sampler\n";
		return false;
	}
	return true;
}

VkFormat selectShadowFormat()
{
	const VkFormat candidates[] = {
		VK_FORMAT_D32_SFLOAT,
		VK_FORMAT_D32_SFLOAT_S8_UINT,
		VK_FORMAT_D24_UNORM_S8_UINT,
	};

	for (VkFormat format : candidates) {
		VkFormatProperties properties{};
		vkGetPhysicalDeviceFormatProperties(graphics::internal::context.physical_device, format, &properties);
		const VkFormatFeatureFlags features = properties.optimalTilingFeatures;
		if ((features & VK_FORMAT_FEATURE_DEPTH_STENCIL_ATTACHMENT_BIT) != 0 &&
			(features & VK_FORMAT_FEATURE_SAMPLED_IMAGE_BIT) != 0) {
			return format;
		}
	}
	return VK_FORMAT_UNDEFINED;
}

void destroyShadowTarget(ShadowTarget& target)
{
	auto& context = graphics::internal::context;
	if (target.view != VK_NULL_HANDLE) {
		vkDestroyImageView(context.device, target.view, nullptr);
		target.view = VK_NULL_HANDLE;
	}
	if (target.image != VK_NULL_HANDLE) {
		vmaDestroyImage(context.allocator, target.image, target.allocation);
		target.image = VK_NULL_HANDLE;
		target.allocation = VK_NULL_HANDLE;
	}
	target.layout = VK_IMAGE_LAYOUT_UNDEFINED;
}

bool createShadowTarget(ShadowTarget& target)
{
	VkImageCreateInfo imageInfo{};
	imageInfo.sType = VK_STRUCTURE_TYPE_IMAGE_CREATE_INFO;
	imageInfo.imageType = VK_IMAGE_TYPE_2D;
	imageInfo.format = shadowFormat;
	imageInfo.extent = {kShadowMapSize, kShadowMapSize, 1};
	imageInfo.mipLevels = 1;
	imageInfo.arrayLayers = 1;
	imageInfo.samples = VK_SAMPLE_COUNT_1_BIT;
	imageInfo.tiling = VK_IMAGE_TILING_OPTIMAL;
	imageInfo.usage = VK_IMAGE_USAGE_DEPTH_STENCIL_ATTACHMENT_BIT | VK_IMAGE_USAGE_SAMPLED_BIT;
	imageInfo.sharingMode = VK_SHARING_MODE_EXCLUSIVE;
	imageInfo.initialLayout = VK_IMAGE_LAYOUT_UNDEFINED;

	VmaAllocationCreateInfo allocationInfo{};
	allocationInfo.usage = VMA_MEMORY_USAGE_AUTO_PREFER_DEVICE;
	allocationInfo.requiredFlags = VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT;
	if (vmaCreateImage(graphics::internal::context.allocator, &imageInfo, &allocationInfo,
					   &target.image, &target.allocation, nullptr) != VK_SUCCESS) {
		std::cerr << "Failed to create shadow map image\n";
		return false;
	}

	VkImageViewCreateInfo viewInfo{};
	viewInfo.sType = VK_STRUCTURE_TYPE_IMAGE_VIEW_CREATE_INFO;
	viewInfo.image = target.image;
	viewInfo.viewType = VK_IMAGE_VIEW_TYPE_2D;
	viewInfo.format = shadowFormat;
	viewInfo.subresourceRange.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT;
	viewInfo.subresourceRange.levelCount = 1;
	viewInfo.subresourceRange.layerCount = 1;
	if (vkCreateImageView(graphics::internal::context.device, &viewInfo, nullptr, &target.view) != VK_SUCCESS) {
		std::cerr << "Failed to create shadow map view\n";
		destroyShadowTarget(target);
		return false;
	}

	target.layout = VK_IMAGE_LAYOUT_UNDEFINED;
	return true;
}

bool createShadowSampler()
{
	VkSamplerCreateInfo info{};
	info.sType = VK_STRUCTURE_TYPE_SAMPLER_CREATE_INFO;
	info.magFilter = VK_FILTER_LINEAR;
	info.minFilter = VK_FILTER_LINEAR;
	info.mipmapMode = VK_SAMPLER_MIPMAP_MODE_NEAREST;
	info.addressModeU = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
	info.addressModeV = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
	info.addressModeW = VK_SAMPLER_ADDRESS_MODE_CLAMP_TO_BORDER;
	info.borderColor = VK_BORDER_COLOR_FLOAT_OPAQUE_WHITE;
	info.compareEnable = VK_TRUE;
	info.compareOp = VK_COMPARE_OP_LESS;
	info.maxLod = 0.0f;
	if (vkCreateSampler(graphics::internal::context.device, &info, nullptr, &shadowSampler) != VK_SUCCESS) {
		std::cerr << "Failed to create shadow comparison sampler\n";
		return false;
	}
	return true;
}

bool createShadowResources()
{
	shadowFormat = selectShadowFormat();
	if (shadowFormat == VK_FORMAT_UNDEFINED) {
		std::cerr << "No depth format can be sampled as a shadow map\n";
		return false;
	}
	return createShadowTarget(directionalShadow) && createShadowTarget(spotShadow) && createShadowSampler();
}

void addQuad(std::vector<Vertex>& vertices, std::vector<uint32_t>& indices, Vec3 a, Vec3 b, Vec3 c, Vec3 d, Vec3 normal, float uScale, float vScale)
{
	const uint32_t base = static_cast<uint32_t>(vertices.size());
	const Vec3 corners[4] = {a, b, c, d};
	const float uvs[4][2] = {
		{0.0f, 0.0f},
		{uScale, 0.0f},
		{uScale, vScale},
		{0.0f, vScale},
	};
	for (int i = 0; i < 4; ++i) {
		Vertex vertex{};
		vertex.position[0] = corners[i].x;
		vertex.position[1] = corners[i].y;
		vertex.position[2] = corners[i].z;
		vertex.normal[0] = normal.x;
		vertex.normal[1] = normal.y;
		vertex.normal[2] = normal.z;
		vertex.uv[0] = uvs[i][0];
		vertex.uv[1] = uvs[i][1];
		vertices.push_back(vertex);
	}
	indices.push_back(base);
	indices.push_back(base + 1);
	indices.push_back(base + 2);
	indices.push_back(base);
	indices.push_back(base + 2);
	indices.push_back(base + 3);
}

bool createMesh(const std::vector<Vertex>& vertices, const std::vector<uint32_t>& indices, Mesh& mesh)
{
	mesh.indexCount = static_cast<uint32_t>(indices.size());
	if (!uploadDeviceBuffer(vertices.data(), vertices.size() * sizeof(Vertex), VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, mesh.vertices)) {
		return false;
	}
	if (!uploadDeviceBuffer(indices.data(), indices.size() * sizeof(uint32_t), VK_BUFFER_USAGE_INDEX_BUFFER_BIT, mesh.indices)) {
		destroyBuffer(mesh.vertices);
		mesh.indexCount = 0;
		return false;
	}
	return true;
}

bool createSphereMesh()
{
	constexpr uint32_t segments = 10;
	constexpr uint32_t rings = 9;

	std::vector<Vertex> vertices;
	std::vector<uint32_t> indices;
	vertices.reserve((segments + 1) * (rings + 1));
	indices.reserve(segments * rings * 6);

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
			vertex.uv[0] = u;
			vertex.uv[1] = v;
			vertices.push_back(vertex);
		}
	}

	for (uint32_t ring = 0; ring < rings; ++ring) {
		for (uint32_t segment = 0; segment < segments; ++segment) {
			const uint32_t current = ring * (segments + 1) + segment;
			const uint32_t next = current + segments + 1;

			indices.push_back(current);
			indices.push_back(next);
			indices.push_back(current + 1);

			indices.push_back(current + 1);
			indices.push_back(next);
			indices.push_back(next + 1);
		}
	}

	std::cout << "Sphere created: " << vertices.size() << " vertices, " << indices.size() << " indices\n";
	return createMesh(vertices, indices, sphereMesh);
}

bool createFloorMesh()
{
	std::vector<Vertex> vertices;
	std::vector<uint32_t> indices;
	addQuad(vertices, indices, vec3(-1.0f, 0.0f, -1.0f), vec3(1.0f, 0.0f, -1.0f), vec3(1.0f, 0.0f, 1.0f), vec3(-1.0f, 0.0f, 1.0f), vec3(0.0f, 1.0f, 0.0f), 6.0f, 6.0f);
	return createMesh(vertices, indices, floorMesh);
}

bool createWallMesh()
{
	std::vector<Vertex> vertices;
	std::vector<uint32_t> indices;
	addQuad(vertices, indices, vec3(-1.0f, -1.0f, 0.0f), vec3(1.0f, -1.0f, 0.0f), vec3(1.0f, 1.0f, 0.0f), vec3(-1.0f, 1.0f, 0.0f), vec3(0.0f, 0.0f, 1.0f), 4.0f, 2.0f);
	return createMesh(vertices, indices, wallMesh);
}

bool createCubeMesh()
{
	std::vector<Vertex> vertices;
	std::vector<uint32_t> indices;
	const float h = 0.5f;
	addQuad(vertices, indices, vec3(-h, -h, h), vec3(h, -h, h), vec3(h, h, h), vec3(-h, h, h), vec3(0.0f, 0.0f, 1.0f), 1.0f, 1.0f);
	addQuad(vertices, indices, vec3(h, -h, -h), vec3(-h, -h, -h), vec3(-h, h, -h), vec3(h, h, -h), vec3(0.0f, 0.0f, -1.0f), 1.0f, 1.0f);
	addQuad(vertices, indices, vec3(h, -h, h), vec3(h, -h, -h), vec3(h, h, -h), vec3(h, h, h), vec3(1.0f, 0.0f, 0.0f), 1.0f, 1.0f);
	addQuad(vertices, indices, vec3(-h, -h, -h), vec3(-h, -h, h), vec3(-h, h, h), vec3(-h, h, -h), vec3(-1.0f, 0.0f, 0.0f), 1.0f, 1.0f);
	addQuad(vertices, indices, vec3(-h, h, h), vec3(h, h, h), vec3(h, h, -h), vec3(-h, h, -h), vec3(0.0f, 1.0f, 0.0f), 1.0f, 1.0f);
	addQuad(vertices, indices, vec3(-h, -h, -h), vec3(h, -h, -h), vec3(h, -h, h), vec3(-h, -h, h), vec3(0.0f, -1.0f, 0.0f), 1.0f, 1.0f);
	return createMesh(vertices, indices, cubeMesh);
}

bool loadMaterials()
{
	if (loadTextureFile("assets/black.png", VK_FORMAT_R8G8B8A8_UNORM) != 0) {
		std::cerr << "Black fallback texture must be texture 0\n";
		return false;
	}

	for (Material& material : materials) {
		material.albedoIndex = loadTextureFile(material.albedo, VK_FORMAT_R8G8B8A8_SRGB);
		material.specularIndex = material.specular == nullptr ? 0 : loadTextureFile(material.specular, VK_FORMAT_R8G8B8A8_UNORM);
		material.emissiveIndex = material.emissive == nullptr ? 0 : loadTextureFile(material.emissive, VK_FORMAT_R8G8B8A8_UNORM);
		if (material.albedoIndex < 0 || material.specularIndex < 0 || material.emissiveIndex < 0) {
			return false;
		}
	}
	return true;
}

bool createDescriptors()
{
	auto& device = graphics::internal::context.device;

	VkDescriptorSetLayoutBinding sceneBindings[5]{};
	sceneBindings[0].binding = 0;
	sceneBindings[0].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
	sceneBindings[0].descriptorCount = 1;
	sceneBindings[0].stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;

	sceneBindings[1].binding = 1;
	sceneBindings[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
	sceneBindings[1].descriptorCount = 1;
	sceneBindings[1].stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;

	sceneBindings[2].binding = 2;
	sceneBindings[2].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
	sceneBindings[2].descriptorCount = 1;
	sceneBindings[2].stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;

	sceneBindings[3].binding = 3;
	sceneBindings[3].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
	sceneBindings[3].descriptorCount = 1;
	sceneBindings[3].stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;

	sceneBindings[4].binding = 4;
	sceneBindings[4].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
	sceneBindings[4].descriptorCount = 1;
	sceneBindings[4].stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;

	VkDescriptorSetLayoutCreateInfo sceneLayoutInfo{};
	sceneLayoutInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
	sceneLayoutInfo.bindingCount = 5;
	sceneLayoutInfo.pBindings = sceneBindings;
	if (vkCreateDescriptorSetLayout(device, &sceneLayoutInfo, nullptr, &sceneSetLayout) != VK_SUCCESS) {
		std::cerr << "Failed to create scene descriptor set layout\n";
		return false;
	}

	VkDescriptorSetLayoutBinding modelBindings[4]{};
	modelBindings[0].binding = 0;
	modelBindings[0].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC;
	modelBindings[0].descriptorCount = 1;
	modelBindings[0].stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;

	for (uint32_t binding = 1; binding <= 3; ++binding) {
		modelBindings[binding].binding = binding;
		modelBindings[binding].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
		modelBindings[binding].descriptorCount = 1;
		modelBindings[binding].stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
	}

	VkDescriptorSetLayoutCreateInfo modelLayoutInfo{};
	modelLayoutInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO;
	modelLayoutInfo.bindingCount = 4;
	modelLayoutInfo.pBindings = modelBindings;
	if (vkCreateDescriptorSetLayout(device, &modelLayoutInfo, nullptr, &modelSetLayout) != VK_SUCCESS) {
		std::cerr << "Failed to create model descriptor set layout\n";
		return false;
	}

	VkDescriptorPoolSize poolSizes[4]{};
	poolSizes[0].type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
	poolSizes[0].descriptorCount = 1;
	poolSizes[1].type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
	poolSizes[1].descriptorCount = 2;
	poolSizes[2].type = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC;
	poolSizes[2].descriptorCount = static_cast<uint32_t>(materials.size());
	poolSizes[3].type = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
	poolSizes[3].descriptorCount = static_cast<uint32_t>(materials.size() * 3 + 2);

	VkDescriptorPoolCreateInfo poolInfo{};
	poolInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO;
	poolInfo.maxSets = static_cast<uint32_t>(1 + materials.size());
	poolInfo.poolSizeCount = 4;
	poolInfo.pPoolSizes = poolSizes;
	if (vkCreateDescriptorPool(device, &poolInfo, nullptr, &descriptorPool) != VK_SUCCESS) {
		std::cerr << "Failed to create descriptor pool\n";
		return false;
	}

	std::vector<VkDescriptorSetLayout> layouts(1 + materials.size(), modelSetLayout);
	layouts[0] = sceneSetLayout;
	std::vector<VkDescriptorSet> sets(layouts.size());

	VkDescriptorSetAllocateInfo allocateInfo{};
	allocateInfo.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO;
	allocateInfo.descriptorPool = descriptorPool;
	allocateInfo.descriptorSetCount = static_cast<uint32_t>(layouts.size());
	allocateInfo.pSetLayouts = layouts.data();
	if (vkAllocateDescriptorSets(device, &allocateInfo, sets.data()) != VK_SUCCESS) {
		std::cerr << "Failed to allocate descriptor sets\n";
		return false;
	}

	sceneSet = sets[0];
	for (size_t i = 0; i < materials.size(); ++i) {
		materials[i].set = sets[i + 1];
	}

	VkDescriptorBufferInfo sceneInfo{sceneBuffer.buffer, 0, sizeof(SceneUniform)};
	VkDescriptorBufferInfo pointInfo{pointLightBuffer.buffer, 0, VK_WHOLE_SIZE};
	VkDescriptorBufferInfo spotInfo{spotLightBuffer.buffer, 0, VK_WHOLE_SIZE};

	VkWriteDescriptorSet sceneWrites[3]{};
	sceneWrites[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
	sceneWrites[0].dstSet = sceneSet;
	sceneWrites[0].dstBinding = 0;
	sceneWrites[0].descriptorCount = 1;
	sceneWrites[0].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER;
	sceneWrites[0].pBufferInfo = &sceneInfo;

	sceneWrites[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
	sceneWrites[1].dstSet = sceneSet;
	sceneWrites[1].dstBinding = 1;
	sceneWrites[1].descriptorCount = 1;
	sceneWrites[1].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
	sceneWrites[1].pBufferInfo = &pointInfo;

	sceneWrites[2].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
	sceneWrites[2].dstSet = sceneSet;
	sceneWrites[2].dstBinding = 2;
	sceneWrites[2].descriptorCount = 1;
	sceneWrites[2].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
	sceneWrites[2].pBufferInfo = &spotInfo;

	VkDescriptorImageInfo shadowImages[2]{};
	shadowImages[0].sampler = shadowSampler;
	shadowImages[0].imageView = directionalShadow.view;
	shadowImages[0].imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
	shadowImages[1].sampler = shadowSampler;
	shadowImages[1].imageView = spotShadow.view;
	shadowImages[1].imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;

	VkWriteDescriptorSet shadowWrites[2]{};
	shadowWrites[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
	shadowWrites[0].dstSet = sceneSet;
	shadowWrites[0].dstBinding = 3;
	shadowWrites[0].descriptorCount = 1;
	shadowWrites[0].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
	shadowWrites[0].pImageInfo = &shadowImages[0];
	shadowWrites[1].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
	shadowWrites[1].dstSet = sceneSet;
	shadowWrites[1].dstBinding = 4;
	shadowWrites[1].descriptorCount = 1;
	shadowWrites[1].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
	shadowWrites[1].pImageInfo = &shadowImages[1];

	VkWriteDescriptorSet allSceneWrites[5]{};
	allSceneWrites[0] = sceneWrites[0];
	allSceneWrites[1] = sceneWrites[1];
	allSceneWrites[2] = sceneWrites[2];
	allSceneWrites[3] = shadowWrites[0];
	allSceneWrites[4] = shadowWrites[1];
	vkUpdateDescriptorSets(device, 5, allSceneWrites, 0, nullptr);

	for (Material& material : materials) {
		VkDescriptorBufferInfo modelInfo{modelBuffer.buffer, 0, sizeof(ModelUniform)};
		VkDescriptorImageInfo images[3]{};
		const int textureIndices[3] = {material.albedoIndex, material.specularIndex, material.emissiveIndex};
		for (int i = 0; i < 3; ++i) {
			images[i].sampler = textureSampler;
			images[i].imageView = textures[textureIndices[i]].view;
			images[i].imageLayout = VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL;
		}

		VkWriteDescriptorSet writes[4]{};
		writes[0].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
		writes[0].dstSet = material.set;
		writes[0].dstBinding = 0;
		writes[0].descriptorCount = 1;
		writes[0].descriptorType = VK_DESCRIPTOR_TYPE_UNIFORM_BUFFER_DYNAMIC;
		writes[0].pBufferInfo = &modelInfo;
		for (uint32_t binding = 1; binding <= 3; ++binding) {
			writes[binding].sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET;
			writes[binding].dstSet = material.set;
			writes[binding].dstBinding = binding;
			writes[binding].descriptorCount = 1;
			writes[binding].descriptorType = VK_DESCRIPTOR_TYPE_COMBINED_IMAGE_SAMPLER;
			writes[binding].pImageInfo = &images[binding - 1];
		}
		vkUpdateDescriptorSets(device, 4, writes, 0, nullptr);
	}

	return true;
}

bool createLitPipeline()
{
	VkPipelineShaderStageCreateInfo stages[2]{};
	stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
	stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
	stages[0].module = sphereVertexShader;
	stages[0].pName = "main";
	stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
	stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
	stages[1].module = sphereFragmentShader;
	stages[1].pName = "main";

	VkVertexInputBindingDescription binding{};
	binding.binding = 0;
	binding.stride = sizeof(Vertex);
	binding.inputRate = VK_VERTEX_INPUT_RATE_VERTEX;

	VkVertexInputAttributeDescription attributes[3]{};
	attributes[0].location = 0;
	attributes[0].binding = 0;
	attributes[0].format = VK_FORMAT_R32G32B32_SFLOAT;
	attributes[0].offset = offsetof(Vertex, position);
	attributes[1].location = 1;
	attributes[1].binding = 0;
	attributes[1].format = VK_FORMAT_R32G32B32_SFLOAT;
	attributes[1].offset = offsetof(Vertex, normal);
	attributes[2].location = 2;
	attributes[2].binding = 0;
	attributes[2].format = VK_FORMAT_R32G32_SFLOAT;
	attributes[2].offset = offsetof(Vertex, uv);

	VkPipelineVertexInputStateCreateInfo vertexInput{};
	vertexInput.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
	vertexInput.vertexBindingDescriptionCount = 1;
	vertexInput.pVertexBindingDescriptions = &binding;
	vertexInput.vertexAttributeDescriptionCount = 3;
	vertexInput.pVertexAttributeDescriptions = attributes;

	VkPipelineInputAssemblyStateCreateInfo inputAssembly{};
	inputAssembly.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
	inputAssembly.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;

	VkPipelineViewportStateCreateInfo viewportState{};
	viewportState.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
	viewportState.viewportCount = 1;
	viewportState.scissorCount = 1;

	VkPipelineRasterizationStateCreateInfo rasterizer{};
	rasterizer.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
	rasterizer.polygonMode = VK_POLYGON_MODE_FILL;
	rasterizer.cullMode = VK_CULL_MODE_NONE;
	rasterizer.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
	rasterizer.lineWidth = 1.0f;

	VkPipelineMultisampleStateCreateInfo multisampling{};
	multisampling.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
	multisampling.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

	VkPipelineDepthStencilStateCreateInfo depthStencil{};
	depthStencil.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
	depthStencil.depthTestEnable = VK_TRUE;
	depthStencil.depthWriteEnable = VK_TRUE;
	depthStencil.depthCompareOp = VK_COMPARE_OP_LESS;

	VkPipelineColorBlendAttachmentState colorBlendAttachment{};
	colorBlendAttachment.colorWriteMask =
		VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
		VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;

	VkPipelineColorBlendStateCreateInfo colorBlending{};
	colorBlending.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
	colorBlending.attachmentCount = 1;
	colorBlending.pAttachments = &colorBlendAttachment;

	VkDynamicState dynamicStates[] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
	VkPipelineDynamicStateCreateInfo dynamicState{};
	dynamicState.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
	dynamicState.dynamicStateCount = 2;
	dynamicState.pDynamicStates = dynamicStates;

	VkPushConstantRange samplingRange{};
	samplingRange.stageFlags = VK_SHADER_STAGE_FRAGMENT_BIT;
	samplingRange.offset = 0;
	samplingRange.size = sizeof(SamplingPush);

	const VkDescriptorSetLayout setLayouts[] = {sceneSetLayout, modelSetLayout};
	VkPipelineLayoutCreateInfo layoutInfo{};
	layoutInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
	layoutInfo.setLayoutCount = 2;
	layoutInfo.pSetLayouts = setLayouts;
	layoutInfo.pushConstantRangeCount = 1;
	layoutInfo.pPushConstantRanges = &samplingRange;
	if (vkCreatePipelineLayout(graphics::internal::context.device, &layoutInfo, nullptr, &litPipelineLayout) != VK_SUCCESS) {
		std::cerr << "Failed to create lit pipeline layout\n";
		return false;
	}

	VkGraphicsPipelineCreateInfo pipelineInfo{};
	pipelineInfo.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
	pipelineInfo.stageCount = 2;
	pipelineInfo.pStages = stages;
	pipelineInfo.pVertexInputState = &vertexInput;
	pipelineInfo.pInputAssemblyState = &inputAssembly;
	pipelineInfo.pViewportState = &viewportState;
	pipelineInfo.pRasterizationState = &rasterizer;
	pipelineInfo.pMultisampleState = &multisampling;
	pipelineInfo.pDepthStencilState = &depthStencil;
	pipelineInfo.pColorBlendState = &colorBlending;
	pipelineInfo.pDynamicState = &dynamicState;
	pipelineInfo.layout = litPipelineLayout;
	pipelineInfo.renderPass = graphics::internal::context.render_pass;
	pipelineInfo.subpass = 0;

	if (vkCreateGraphicsPipelines(graphics::internal::context.device, VK_NULL_HANDLE, 1, &pipelineInfo, nullptr, &litPipeline) != VK_SUCCESS) {
		std::cerr << "Failed to create lit pipeline\n";
		return false;
	}
	return true;
}

bool createUnlitPipeline(VkPrimitiveTopology topology, uint32_t stride, VkPipeline& pipeline)
{
	VkPipelineShaderStageCreateInfo stages[2]{};
	stages[0].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
	stages[0].stage = VK_SHADER_STAGE_VERTEX_BIT;
	stages[0].module = unlitVertexShader;
	stages[0].pName = "main";
	stages[1].sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
	stages[1].stage = VK_SHADER_STAGE_FRAGMENT_BIT;
	stages[1].module = unlitFragmentShader;
	stages[1].pName = "main";

	VkVertexInputBindingDescription binding{};
	binding.binding = 0;
	binding.stride = stride;
	binding.inputRate = VK_VERTEX_INPUT_RATE_VERTEX;

	VkVertexInputAttributeDescription attribute{};
	attribute.location = 0;
	attribute.binding = 0;
	attribute.format = VK_FORMAT_R32G32B32_SFLOAT;
	attribute.offset = 0;

	VkPipelineVertexInputStateCreateInfo vertexInput{};
	vertexInput.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
	vertexInput.vertexBindingDescriptionCount = 1;
	vertexInput.pVertexBindingDescriptions = &binding;
	vertexInput.vertexAttributeDescriptionCount = 1;
	vertexInput.pVertexAttributeDescriptions = &attribute;

	VkPipelineInputAssemblyStateCreateInfo inputAssembly{};
	inputAssembly.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
	inputAssembly.topology = topology;

	VkPipelineViewportStateCreateInfo viewportState{};
	viewportState.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
	viewportState.viewportCount = 1;
	viewportState.scissorCount = 1;

	VkPipelineRasterizationStateCreateInfo rasterizer{};
	rasterizer.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
	rasterizer.polygonMode = VK_POLYGON_MODE_FILL;
	rasterizer.cullMode = VK_CULL_MODE_NONE;
	rasterizer.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
	rasterizer.lineWidth = 1.0f;

	VkPipelineMultisampleStateCreateInfo multisampling{};
	multisampling.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
	multisampling.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

	VkPipelineDepthStencilStateCreateInfo depthStencil{};
	depthStencil.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
	depthStencil.depthTestEnable = VK_TRUE;
	depthStencil.depthWriteEnable = VK_TRUE;
	depthStencil.depthCompareOp = VK_COMPARE_OP_LESS;

	VkPipelineColorBlendAttachmentState colorBlendAttachment{};
	colorBlendAttachment.colorWriteMask =
		VK_COLOR_COMPONENT_R_BIT | VK_COLOR_COMPONENT_G_BIT |
		VK_COLOR_COMPONENT_B_BIT | VK_COLOR_COMPONENT_A_BIT;

	VkPipelineColorBlendStateCreateInfo colorBlending{};
	colorBlending.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;
	colorBlending.attachmentCount = 1;
	colorBlending.pAttachments = &colorBlendAttachment;

	VkDynamicState dynamicStates[] = {VK_DYNAMIC_STATE_VIEWPORT, VK_DYNAMIC_STATE_SCISSOR};
	VkPipelineDynamicStateCreateInfo dynamicState{};
	dynamicState.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
	dynamicState.dynamicStateCount = 2;
	dynamicState.pDynamicStates = dynamicStates;

	VkGraphicsPipelineCreateInfo pipelineInfo{};
	pipelineInfo.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
	pipelineInfo.stageCount = 2;
	pipelineInfo.pStages = stages;
	pipelineInfo.pVertexInputState = &vertexInput;
	pipelineInfo.pInputAssemblyState = &inputAssembly;
	pipelineInfo.pViewportState = &viewportState;
	pipelineInfo.pRasterizationState = &rasterizer;
	pipelineInfo.pMultisampleState = &multisampling;
	pipelineInfo.pDepthStencilState = &depthStencil;
	pipelineInfo.pColorBlendState = &colorBlending;
	pipelineInfo.pDynamicState = &dynamicState;
	pipelineInfo.layout = unlitPipelineLayout;
	pipelineInfo.renderPass = graphics::internal::context.render_pass;
	pipelineInfo.subpass = 0;

	if (vkCreateGraphicsPipelines(graphics::internal::context.device, VK_NULL_HANDLE, 1, &pipelineInfo, nullptr, &pipeline) != VK_SUCCESS) {
		std::cerr << "Failed to create unlit pipeline\n";
		return false;
	}
	return true;
}

bool createShadowPipeline()
{
	VkPipelineShaderStageCreateInfo stage{};
	stage.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO;
	stage.stage = VK_SHADER_STAGE_VERTEX_BIT;
	stage.module = shadowVertexShader;
	stage.pName = "main";

	VkVertexInputBindingDescription binding{};
	binding.binding = 0;
	binding.stride = sizeof(Vertex);
	binding.inputRate = VK_VERTEX_INPUT_RATE_VERTEX;

	VkVertexInputAttributeDescription attribute{};
	attribute.location = 0;
	attribute.binding = 0;
	attribute.format = VK_FORMAT_R32G32B32_SFLOAT;
	attribute.offset = offsetof(Vertex, position);

	VkPipelineVertexInputStateCreateInfo vertexInput{};
	vertexInput.sType = VK_STRUCTURE_TYPE_PIPELINE_VERTEX_INPUT_STATE_CREATE_INFO;
	vertexInput.vertexBindingDescriptionCount = 1;
	vertexInput.pVertexBindingDescriptions = &binding;
	vertexInput.vertexAttributeDescriptionCount = 1;
	vertexInput.pVertexAttributeDescriptions = &attribute;

	VkPipelineInputAssemblyStateCreateInfo inputAssembly{};
	inputAssembly.sType = VK_STRUCTURE_TYPE_PIPELINE_INPUT_ASSEMBLY_STATE_CREATE_INFO;
	inputAssembly.topology = VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST;

	VkPipelineViewportStateCreateInfo viewportState{};
	viewportState.sType = VK_STRUCTURE_TYPE_PIPELINE_VIEWPORT_STATE_CREATE_INFO;
	viewportState.viewportCount = 1;
	viewportState.scissorCount = 1;

	VkPipelineRasterizationStateCreateInfo rasterizer{};
	rasterizer.sType = VK_STRUCTURE_TYPE_PIPELINE_RASTERIZATION_STATE_CREATE_INFO;
	rasterizer.depthBiasEnable = VK_TRUE;
	rasterizer.polygonMode = VK_POLYGON_MODE_FILL;
	rasterizer.cullMode = VK_CULL_MODE_NONE;
	rasterizer.frontFace = VK_FRONT_FACE_COUNTER_CLOCKWISE;
	rasterizer.lineWidth = 1.0f;

	VkPipelineMultisampleStateCreateInfo multisampling{};
	multisampling.sType = VK_STRUCTURE_TYPE_PIPELINE_MULTISAMPLE_STATE_CREATE_INFO;
	multisampling.rasterizationSamples = VK_SAMPLE_COUNT_1_BIT;

	VkPipelineDepthStencilStateCreateInfo depthStencil{};
	depthStencil.sType = VK_STRUCTURE_TYPE_PIPELINE_DEPTH_STENCIL_STATE_CREATE_INFO;
	depthStencil.depthTestEnable = VK_TRUE;
	depthStencil.depthWriteEnable = VK_TRUE;
	depthStencil.depthCompareOp = VK_COMPARE_OP_LESS;

	VkPipelineColorBlendStateCreateInfo colorBlending{};
	colorBlending.sType = VK_STRUCTURE_TYPE_PIPELINE_COLOR_BLEND_STATE_CREATE_INFO;

	VkDynamicState dynamicStates[] = {
		VK_DYNAMIC_STATE_VIEWPORT,
		VK_DYNAMIC_STATE_SCISSOR,
		VK_DYNAMIC_STATE_DEPTH_BIAS,
	};
	VkPipelineDynamicStateCreateInfo dynamicState{};
	dynamicState.sType = VK_STRUCTURE_TYPE_PIPELINE_DYNAMIC_STATE_CREATE_INFO;
	dynamicState.dynamicStateCount = 3;
	dynamicState.pDynamicStates = dynamicStates;

	VkPushConstantRange pushConstantRange{};
	pushConstantRange.stageFlags = VK_SHADER_STAGE_VERTEX_BIT;
	pushConstantRange.offset = 0;
	pushConstantRange.size = sizeof(ShadowPush);

	const VkDescriptorSetLayout setLayouts[] = {sceneSetLayout, modelSetLayout};
	VkPipelineLayoutCreateInfo layoutInfo{};
	layoutInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
	layoutInfo.setLayoutCount = 2;
	layoutInfo.pSetLayouts = setLayouts;
	layoutInfo.pushConstantRangeCount = 1;
	layoutInfo.pPushConstantRanges = &pushConstantRange;
	if (vkCreatePipelineLayout(graphics::internal::context.device, &layoutInfo, nullptr, &shadowPipelineLayout) != VK_SUCCESS) {
		std::cerr << "Failed to create shadow pipeline layout\n";
		return false;
	}

	VkPipelineRenderingCreateInfo renderingInfo{};
	renderingInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_RENDERING_CREATE_INFO;
	renderingInfo.depthAttachmentFormat = shadowFormat;

	VkGraphicsPipelineCreateInfo pipelineInfo{};
	pipelineInfo.sType = VK_STRUCTURE_TYPE_GRAPHICS_PIPELINE_CREATE_INFO;
	pipelineInfo.pNext = &renderingInfo;
	pipelineInfo.stageCount = 1;
	pipelineInfo.pStages = &stage;
	pipelineInfo.pVertexInputState = &vertexInput;
	pipelineInfo.pInputAssemblyState = &inputAssembly;
	pipelineInfo.pViewportState = &viewportState;
	pipelineInfo.pRasterizationState = &rasterizer;
	pipelineInfo.pMultisampleState = &multisampling;
	pipelineInfo.pDepthStencilState = &depthStencil;
	pipelineInfo.pColorBlendState = &colorBlending;
	pipelineInfo.pDynamicState = &dynamicState;
	pipelineInfo.layout = shadowPipelineLayout;
	pipelineInfo.renderPass = VK_NULL_HANDLE;

	if (vkCreateGraphicsPipelines(graphics::internal::context.device, VK_NULL_HANDLE, 1, &pipelineInfo, nullptr, &shadowPipeline) != VK_SUCCESS) {
		std::cerr << "Failed to create shadow pipeline\n";
		return false;
	}
	return true;
}

bool createPipelines()
{
	sphereVertexShader = createShaderModule("shaders/sphere.vert.spv");
	sphereFragmentShader = createShaderModule("shaders/sphere.frag.spv");
	shadowVertexShader = createShaderModule("shaders/shadow.vert.spv");
	unlitVertexShader = createShaderModule("shaders/unlit.vert.spv");
	unlitFragmentShader = createShaderModule("shaders/unlit.frag.spv");
	if (sphereVertexShader == VK_NULL_HANDLE || sphereFragmentShader == VK_NULL_HANDLE ||
		shadowVertexShader == VK_NULL_HANDLE ||
		unlitVertexShader == VK_NULL_HANDLE || unlitFragmentShader == VK_NULL_HANDLE) {
		return false;
	}

	if (!createLitPipeline() || !createShadowPipeline()) {
		return false;
	}

	VkPushConstantRange pushConstantRange{};
	pushConstantRange.stageFlags = VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT;
	pushConstantRange.offset = 0;
	pushConstantRange.size = sizeof(PushConstants);

	VkPipelineLayoutCreateInfo layoutInfo{};
	layoutInfo.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO;
	layoutInfo.pushConstantRangeCount = 1;
	layoutInfo.pPushConstantRanges = &pushConstantRange;
	if (vkCreatePipelineLayout(graphics::internal::context.device, &layoutInfo, nullptr, &unlitPipelineLayout) != VK_SUCCESS) {
		std::cerr << "Failed to create unlit pipeline layout\n";
		return false;
	}

	if (!createUnlitPipeline(VK_PRIMITIVE_TOPOLOGY_TRIANGLE_LIST, sizeof(Vertex), unlitMeshPipeline)) {
		return false;
	}
	if (!createUnlitPipeline(VK_PRIMITIVE_TOPOLOGY_LINE_LIST, sizeof(LineVertex), unlitLinePipeline)) {
		return false;
	}
	return true;
}

void destroyMesh(Mesh& mesh)
{
	destroyBuffer(mesh.vertices);
	destroyBuffer(mesh.indices);
	mesh.indexCount = 0;
}

void cleanup()
{
	auto& context = graphics::internal::context;
	releaseUploadResources();
	if (context.device == VK_NULL_HANDLE) {
		return;
	}

	vkQueueWaitIdle(context.graphics_queue);

	if (litPipeline != VK_NULL_HANDLE) {
		vkDestroyPipeline(context.device, litPipeline, nullptr);
		litPipeline = VK_NULL_HANDLE;
	}
	if (shadowPipeline != VK_NULL_HANDLE) {
		vkDestroyPipeline(context.device, shadowPipeline, nullptr);
		shadowPipeline = VK_NULL_HANDLE;
	}
	if (unlitMeshPipeline != VK_NULL_HANDLE) {
		vkDestroyPipeline(context.device, unlitMeshPipeline, nullptr);
		unlitMeshPipeline = VK_NULL_HANDLE;
	}
	if (unlitLinePipeline != VK_NULL_HANDLE) {
		vkDestroyPipeline(context.device, unlitLinePipeline, nullptr);
		unlitLinePipeline = VK_NULL_HANDLE;
	}
	if (litPipelineLayout != VK_NULL_HANDLE) {
		vkDestroyPipelineLayout(context.device, litPipelineLayout, nullptr);
		litPipelineLayout = VK_NULL_HANDLE;
	}
	if (shadowPipelineLayout != VK_NULL_HANDLE) {
		vkDestroyPipelineLayout(context.device, shadowPipelineLayout, nullptr);
		shadowPipelineLayout = VK_NULL_HANDLE;
	}
	if (unlitPipelineLayout != VK_NULL_HANDLE) {
		vkDestroyPipelineLayout(context.device, unlitPipelineLayout, nullptr);
		unlitPipelineLayout = VK_NULL_HANDLE;
	}

	if (descriptorPool != VK_NULL_HANDLE) {
		vkDestroyDescriptorPool(context.device, descriptorPool, nullptr);
		descriptorPool = VK_NULL_HANDLE;
		sceneSet = VK_NULL_HANDLE;
		for (Material& material : materials) {
			material.set = VK_NULL_HANDLE;
		}
	}
	if (sceneSetLayout != VK_NULL_HANDLE) {
		vkDestroyDescriptorSetLayout(context.device, sceneSetLayout, nullptr);
		sceneSetLayout = VK_NULL_HANDLE;
	}
	if (modelSetLayout != VK_NULL_HANDLE) {
		vkDestroyDescriptorSetLayout(context.device, modelSetLayout, nullptr);
		modelSetLayout = VK_NULL_HANDLE;
	}
	if (textureSampler != VK_NULL_HANDLE) {
		vkDestroySampler(context.device, textureSampler, nullptr);
		textureSampler = VK_NULL_HANDLE;
	}
	if (shadowSampler != VK_NULL_HANDLE) {
		vkDestroySampler(context.device, shadowSampler, nullptr);
		shadowSampler = VK_NULL_HANDLE;
	}
	destroyShadowTarget(directionalShadow);
	destroyShadowTarget(spotShadow);

	VkShaderModule* shaders[] = {&sphereVertexShader, &sphereFragmentShader, &shadowVertexShader, &unlitVertexShader, &unlitFragmentShader};
	for (VkShaderModule* shader : shaders) {
		if (*shader != VK_NULL_HANDLE) {
			vkDestroyShaderModule(context.device, *shader, nullptr);
			*shader = VK_NULL_HANDLE;
		}
	}

	for (GpuTexture& texture : textures) {
		destroyTexture(texture);
	}
	textures.clear();
	textureKeys.clear();

	destroyBuffer(sceneBuffer);
	destroyBuffer(pointLightBuffer);
	destroyBuffer(spotLightBuffer);
	destroyBuffer(modelBuffer);
	destroyBuffer(lineBuffer);
	destroyMesh(sphereMesh);
	destroyMesh(floorMesh);
	destroyMesh(wallMesh);
	destroyMesh(cubeMesh);
}

void packColor(const float color[3], float intensity, float out[4])
{
	out[0] = color[0];
	out[1] = color[1];
	out[2] = color[2];
	out[3] = intensity;
}

Mat4 objectMatrix(const SceneObject& object)
{
	Mat4 model = translation(object.position[0], object.position[1], object.position[2]);
	model = multiply(model, rotationZ(object.rotation[2]));
	model = multiply(model, rotationY(object.rotation[1]));
	model = multiply(model, rotationX(object.rotation[0]));
	model = multiply(model, scaling3(object.scale[0], object.scale[1], object.scale[2]));
	return model;
}

void writeModelUniform(uint32_t index, const SceneObject& object)
{
	ModelUniform uniform{};
	const Mat4 model = objectMatrix(object);
	const Mat4 normals = normalMatrix(model);
	std::memcpy(uniform.model, model.data, sizeof(uniform.model));
	std::memcpy(uniform.normalMatrix, normals.data, sizeof(uniform.normalMatrix));
	uniform.specular[0] = object.specular[0];
	uniform.specular[1] = object.specular[1];
	uniform.specular[2] = object.specular[2];
	uniform.specular[3] = object.shininess;
	std::memcpy(static_cast<char*>(modelBuffer.mapped) + static_cast<size_t>(index) * static_cast<size_t>(modelStride), &uniform, sizeof(uniform));
}

const Mesh& meshFor(MeshId mesh)
{
	switch (mesh) {
	case MeshId::Sphere:
		return sphereMesh;
	case MeshId::Floor:
		return floorMesh;
	case MeshId::Wall:
		return wallMesh;
	case MeshId::Cube:
		return cubeMesh;
	}
	return sphereMesh;
}

void appendLine(std::vector<LineVertex>& lines, Vec3 a, Vec3 b)
{
	if (lines.size() + 2 > kMaxLineVertices) {
		return;
	}
	lines.push_back({{a.x, a.y, a.z}, 0.0f});
	lines.push_back({{b.x, b.y, b.z}, 0.0f});
}

std::vector<LineVertex> buildSpotCones()
{
	std::vector<LineVertex> lines;
	lines.reserve(spotLights.size() * 64);

	constexpr int segments = 24;
	constexpr float coneLength = 1.7f;

	for (const SpotLight& spot : spotLights) {
		const Vec3 direction = normalize(vec3(spot.direction[0], spot.direction[1], spot.direction[2]));
		const Vec3 origin = vec3(spot.position[0], spot.position[1], spot.position[2]);
		const Vec3 helper = std::abs(direction.y) < 0.9f ? vec3(0.0f, 1.0f, 0.0f) : vec3(1.0f, 0.0f, 0.0f);
		const Vec3 right = normalize(cross(helper, direction));
		const Vec3 up = cross(direction, right);
		const float radius = std::tan(radians(spot.outerAngle)) * coneLength;
		const Vec3 center = add(origin, mul(direction, coneLength));

		Vec3 previous{};
		for (int i = 0; i <= segments; ++i) {
			const float angle = 2.0f * kPi * static_cast<float>(i % segments) / static_cast<float>(segments);
			const Vec3 point = add(center, add(mul(right, std::cos(angle) * radius), mul(up, std::sin(angle) * radius)));
			if (i > 0) {
				appendLine(lines, previous, point);
			}
			if (i < segments && i % 3 == 0) {
				appendLine(lines, origin, point);
			}
			previous = point;
		}
	}

	return lines;
}

void drawIndexed(VkCommandBuffer commandBuffer, const Mesh& mesh)
{
	VkDeviceSize offset = 0;
	vkCmdBindVertexBuffers(commandBuffer, 0, 1, &mesh.vertices.buffer, &offset);
	vkCmdBindIndexBuffer(commandBuffer, mesh.indices.buffer, 0, VK_INDEX_TYPE_UINT32);
	vkCmdDrawIndexed(commandBuffer, mesh.indexCount, 1, 0, 0, 0);
}

void drawUnlitSphere(VkCommandBuffer commandBuffer, const Mat4& viewProjection, Vec3 position, float scale, const float color[3])
{
	const Mat4 model = multiply(translation(position.x, position.y, position.z), scaling(scale));
	const Mat4 mvp = multiply(viewProjection, model);

	PushConstants push{};
	std::memcpy(push.mvp, mvp.data, sizeof(push.mvp));
	push.color[0] = color[0];
	push.color[1] = color[1];
	push.color[2] = color[2];
	push.color[3] = 1.0f;

	vkCmdPushConstants(commandBuffer, unlitPipelineLayout,
					   VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
					   0, sizeof(push), &push);
	drawIndexed(commandBuffer, sphereMesh);
}

SceneObject makeObject(const char* name, MeshId mesh, Vec3 position, Vec3 rotation, Vec3 scale, int material, int fancy, float shininess)
{
	SceneObject object{};
	object.name = name;
	object.mesh = mesh;
	object.position[0] = position.x;
	object.position[1] = position.y;
	object.position[2] = position.z;
	object.rotation[0] = rotation.x;
	object.rotation[1] = rotation.y;
	object.rotation[2] = rotation.z;
	object.scale[0] = scale.x;
	object.scale[1] = scale.y;
	object.scale[2] = scale.z;
	object.material = material;
	object.fancy = fancy;
	object.specular[0] = 1.0f;
	object.specular[1] = 1.0f;
	object.specular[2] = 1.0f;
	object.shininess = shininess;
	return object;
}

void setupDefaultScene()
{
	materials = {
		{"Tiles", "assets/albedo_tiles.png", "assets/specular_tiles.png", nullptr},
		{"Plaster", "assets/albedo_plaster.png", nullptr, nullptr},
		{"Bricks", "assets/albedo_bricks.png", "assets/specular_bricks.png", nullptr},
		{"Marble", "assets/albedo_marble.png", "assets/specular_marble.png", "assets/emissive_perlin.png"},
		{"Metal", "assets/albedo_metal.png", "assets/specular_metal.png", nullptr},
		{"Wood", "assets/albedo_wood.png", nullptr, nullptr},
	};

	objects.clear();
	objects.push_back(makeObject("Sphere", MeshId::Sphere, vec3(0.15f, -0.04f, 0.2f), vec3(0.0f, 0.4f, 0.0f), vec3(1.0f, 1.0f, 1.0f), 3, 1, 56.0f));
	objects.push_back(makeObject("Floor", MeshId::Floor, vec3(0.0f, -1.05f, 0.0f), vec3(0.0f, 0.0f, 0.0f), vec3(5.0f, 1.0f, 5.0f), 0, 0, 24.0f));
	objects.push_back(makeObject("Back wall", MeshId::Wall, vec3(0.0f, 1.35f, -5.0f), vec3(0.0f, 0.0f, 0.0f), vec3(5.0f, 2.4f, 1.0f), 2, 0, 12.0f));
	objects.push_back(makeObject("Left wall", MeshId::Wall, vec3(-5.0f, 1.35f, 0.0f), vec3(0.0f, kPi * 0.5f, 0.0f), vec3(5.0f, 2.4f, 1.0f), 1, 0, 8.0f));
	objects.push_back(makeObject("Right wall", MeshId::Wall, vec3(5.0f, 1.35f, 0.0f), vec3(0.0f, -kPi * 0.5f, 0.0f), vec3(5.0f, 2.4f, 1.0f), 1, 0, 8.0f));
	objects.push_back(makeObject("Metal box", MeshId::Cube, vec3(-1.7f, -0.45f, 1.25f), vec3(0.0f, 0.5f, 0.0f), vec3(1.2f, 1.2f, 1.2f), 4, 0, 96.0f));
	objects.push_back(makeObject("Wood box", MeshId::Cube, vec3(1.75f, -0.62f, -0.55f), vec3(0.0f, -0.4f, 0.0f), vec3(1.5f, 0.85f, 1.05f), 5, 0, 16.0f));

	pointLights.clear();
	spotLights.clear();

	PointLight point{};
	point.position[0] = 1.5f;
	point.position[1] = 2.1f;
	point.position[2] = 1.4f;
	point.color[0] = 1.0f;
	point.color[1] = 0.72f;
	point.color[2] = 0.45f;
	point.intensity = 18.0f;
	pointLights.push_back(point);

	SpotLight spot{};
	spot.position[0] = -2.4f;
	spot.position[1] = 2.8f;
	spot.position[2] = 2.2f;
	spot.direction[0] = 2.2f;
	spot.direction[1] = -2.6f;
	spot.direction[2] = -1.8f;
	spot.color[0] = 0.7f;
	spot.color[1] = 0.84f;
	spot.color[2] = 1.0f;
	spot.intensity = 42.0f;
	spot.innerAngle = 12.0f;
	spot.outerAngle = 26.0f;
	spotLights.push_back(spot);
}

const char* materialNameGetter(void* data, int index)
{
	const auto* items = static_cast<const std::vector<Material>*>(data);
	if (index < 0 || index >= static_cast<int>(items->size())) {
		return nullptr;
	}
	return (*items)[index].name;
}

void editObject(SceneObject& object, bool sphereControls)
{
	ImGui::PushID(object.name);
	ImGui::DragFloat3("Position", object.position, 0.02f, -8.0f, 8.0f);
	if (sphereControls) {
		ImGui::SliderAngle("Rotation X", &object.rotation[0], -180.0f, 180.0f);
		ImGui::SliderAngle("Rotation Y", &object.rotation[1], -180.0f, 180.0f);
		ImGui::SliderAngle("Rotation Z", &object.rotation[2], -180.0f, 180.0f);
	}
	ImGui::DragFloat3("Scale", object.scale, 0.02f, 0.05f, 12.0f);
	ImGui::Combo("Texture", &object.material, materialNameGetter, &materials, static_cast<int>(materials.size()));
	ImGui::ColorEdit3("Specular color", object.specular);
	ImGui::SliderFloat("Shininess", &object.shininess, 1.0f, 128.0f);
	if (sphereControls) {
		bool enabled = object.fancy != 0;
		if (ImGui::Checkbox("Non-trivial sampling", &enabled)) {
			object.fancy = enabled ? 1 : 0;
		}
		ImGui::SliderFloat("Sampling UV scale", &fancyUvScale, 1.0f, 8.0f);
		ImGui::SliderFloat("Sampling pulse", &fancyPulse, 0.2f, 5.0f);
	}
	ImGui::PopID();
}

Vec3 safeUp(Vec3 direction)
{
	return std::abs(direction.y) > 0.92f ? vec3(0.0f, 0.0f, 1.0f) : vec3(0.0f, 1.0f, 0.0f);
}

Mat4 directionalLightMatrix()
{
	const float half = shadowOrthoExtent * 0.5f;
	const Vec3 center = vec3(0.0f, 0.2f, 0.0f);
	Vec3 direction = normalize(vec3(directionalDirection[0], directionalDirection[1], directionalDirection[2]));
	const float distance = std::max(shadowOrthoExtent, 1.0f);
	const Vec3 eye = sub(center, mul(direction, distance));
	const Mat4 view = lookAt(eye, center, safeUp(direction));
	const Mat4 projection = ortho(-half, half, -half, half, 0.1f, distance * 2.0f);
	return multiply(projection, view);
}

Mat4 spotLightMatrix()
{
	if (spotLights.empty()) {
		return identity();
	}

	const SpotLight& spot = spotLights[0];
	const Vec3 direction = normalize(vec3(spot.direction[0], spot.direction[1], spot.direction[2]));
	const Vec3 eye = vec3(spot.position[0], spot.position[1], spot.position[2]);
	const Mat4 view = lookAt(eye, add(eye, direction), safeUp(direction));
	const float halfAngle = std::clamp(spot.outerAngle, 1.0f, 75.0f);
	const Mat4 projection = perspective(radians(halfAngle * 2.0f), 1.0f, 0.05f, 40.0f);
	return multiply(projection, view);
}

void transitionShadowTarget(VkCommandBuffer commandBuffer, ShadowTarget& target, VkImageLayout newLayout, VkAccessFlags srcAccess, VkAccessFlags dstAccess, VkPipelineStageFlags srcStage, VkPipelineStageFlags dstStage)
{
	VkImageMemoryBarrier barrier{};
	barrier.sType = VK_STRUCTURE_TYPE_IMAGE_MEMORY_BARRIER;
	barrier.srcAccessMask = target.layout == VK_IMAGE_LAYOUT_UNDEFINED ? 0 : srcAccess;
	barrier.dstAccessMask = dstAccess;
	barrier.oldLayout = target.layout;
	barrier.newLayout = newLayout;
	barrier.srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	barrier.dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
	barrier.image = target.image;
	barrier.subresourceRange.aspectMask = VK_IMAGE_ASPECT_DEPTH_BIT;
	barrier.subresourceRange.levelCount = 1;
	barrier.subresourceRange.layerCount = 1;
	vkCmdPipelineBarrier(commandBuffer, target.layout == VK_IMAGE_LAYOUT_UNDEFINED ? VK_PIPELINE_STAGE_TOP_OF_PIPE_BIT : srcStage, dstStage, 0, 0, nullptr, 0, nullptr, 1, &barrier);
	target.layout = newLayout;
}

void renderShadowMap(VkCommandBuffer commandBuffer, ShadowTarget& target, int32_t lightIndex)
{
	transitionShadowTarget(
		commandBuffer,
		target,
		VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL,
		VK_ACCESS_SHADER_READ_BIT,
		VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_READ_BIT | VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
		VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT,
		VK_PIPELINE_STAGE_EARLY_FRAGMENT_TESTS_BIT);

	VkRenderingAttachmentInfo depthAttachment{};
	depthAttachment.sType = VK_STRUCTURE_TYPE_RENDERING_ATTACHMENT_INFO;
	depthAttachment.imageView = target.view;
	depthAttachment.imageLayout = VK_IMAGE_LAYOUT_DEPTH_ATTACHMENT_OPTIMAL;
	depthAttachment.loadOp = VK_ATTACHMENT_LOAD_OP_CLEAR;
	depthAttachment.storeOp = VK_ATTACHMENT_STORE_OP_STORE;
	depthAttachment.clearValue.depthStencil.depth = 1.0f;

	VkRenderingInfo renderingInfo{};
	renderingInfo.sType = VK_STRUCTURE_TYPE_RENDERING_INFO;
	renderingInfo.renderArea.extent = {kShadowMapSize, kShadowMapSize};
	renderingInfo.layerCount = 1;
	renderingInfo.pDepthAttachment = &depthAttachment;

	vkCmdBeginRendering(commandBuffer, &renderingInfo);

	VkViewport viewport{};
	viewport.width = static_cast<float>(kShadowMapSize);
	viewport.height = static_cast<float>(kShadowMapSize);
	viewport.minDepth = 0.0f;
	viewport.maxDepth = 1.0f;
	vkCmdSetViewport(commandBuffer, 0, 1, &viewport);

	VkRect2D scissor{};
	scissor.extent = {kShadowMapSize, kShadowMapSize};
	vkCmdSetScissor(commandBuffer, 0, 1, &scissor);

	vkCmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_GRAPHICS, shadowPipeline);
	vkCmdSetDepthBias(commandBuffer, shadowDepthBias, 0.0f, shadowDepthSlope);
	vkCmdBindDescriptorSets(commandBuffer, VK_PIPELINE_BIND_POINT_GRAPHICS, shadowPipelineLayout, 0, 1, &sceneSet, 0, nullptr);

	ShadowPush push{};
	push.lightIndex = lightIndex;
	vkCmdPushConstants(commandBuffer, shadowPipelineLayout, VK_SHADER_STAGE_VERTEX_BIT, 0, sizeof(push), &push);

	for (uint32_t i = 0; i < objects.size(); ++i) {
		const int materialIndex = std::clamp(objects[i].material, 0, static_cast<int>(materials.size()) - 1);
		const uint32_t dynamicOffset = static_cast<uint32_t>(static_cast<VkDeviceSize>(i) * modelStride);
		vkCmdBindDescriptorSets(commandBuffer, VK_PIPELINE_BIND_POINT_GRAPHICS, shadowPipelineLayout, 1, 1, &materials[materialIndex].set, 1, &dynamicOffset);
		drawIndexed(commandBuffer, meshFor(objects[i].mesh));
	}

	vkCmdEndRendering(commandBuffer);

	transitionShadowTarget(
		commandBuffer,
		target,
		VK_IMAGE_LAYOUT_SHADER_READ_ONLY_OPTIMAL,
		VK_ACCESS_DEPTH_STENCIL_ATTACHMENT_WRITE_BIT,
		VK_ACCESS_SHADER_READ_BIT,
		VK_PIPELINE_STAGE_LATE_FRAGMENT_TESTS_BIT,
		VK_PIPELINE_STAGE_FRAGMENT_SHADER_BIT);
}

} // namespace

bool initialize()
{
	setupDefaultScene();

	VkPhysicalDeviceProperties properties{};
	vkGetPhysicalDeviceProperties(graphics::internal::context.physical_device, &properties);
	const VkDeviceSize alignment = std::max(properties.limits.minUniformBufferOffsetAlignment, VkDeviceSize{1});
	modelStride = (sizeof(ModelUniform) + alignment - 1) & ~(alignment - 1);

	if (!beginUploads()) {
		cleanup();
		return false;
	}
	if (!createSphereMesh() || !createFloorMesh() || !createWallMesh() || !createCubeMesh() || !loadMaterials()) {
		cleanup();
		return false;
	}
	if (!submitUploads() || !createSampler() || !createShadowResources()) {
		cleanup();
		return false;
	}

	const VkDeviceSize modelBytes = modelStride * static_cast<VkDeviceSize>(objects.size());
	const bool buffersOk =
		createBuffer(sizeof(SceneUniform), VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, sceneBuffer) &&
		createBuffer(sizeof(GpuPointLight) * kMaxPointLights, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, pointLightBuffer) &&
		createBuffer(sizeof(GpuSpotLight) * kMaxSpotLights, VK_BUFFER_USAGE_STORAGE_BUFFER_BIT, spotLightBuffer) &&
		createBuffer(modelBytes, VK_BUFFER_USAGE_UNIFORM_BUFFER_BIT, modelBuffer) &&
		createBuffer(sizeof(LineVertex) * kMaxLineVertices, VK_BUFFER_USAGE_VERTEX_BUFFER_BIT, lineBuffer);

	if (!buffersOk || !createDescriptors() || !createPipelines()) {
		cleanup();
		return false;
	}

	std::cout << "Dynamic model uniform stride: " << modelStride << " bytes, objects: " << objects.size() << '\n';
	return true;
}

void shutdown()
{
	cleanup();
}

void update(double time)
{
	elapsedTime = static_cast<float>(time);
	float dt = static_cast<float>(time - lastTime);
	lastTime = time;
	if (dt < 0.0f || dt > 0.1f) {
		dt = 0.0f;
	}

	ImGuiIO& io = ImGui::GetIO();

	if (!io.WantCaptureMouse) {
		if (ImGui::IsMouseClicked(ImGuiMouseButton_Left)) {
			mouseLooking = true;
			lastMouseX = io.MousePos.x;
			lastMouseY = io.MousePos.y;
		}
		if (ImGui::IsMouseReleased(ImGuiMouseButton_Left)) {
			mouseLooking = false;
		}
		if (mouseLooking) {
			const float deltaX = static_cast<float>(io.MousePos.x - lastMouseX);
			const float deltaY = static_cast<float>(io.MousePos.y - lastMouseY);
			cameraYaw += deltaX * 0.005f;
			cameraPitch -= deltaY * 0.005f;
			const float limit = radians(89.0f);
			cameraPitch = std::clamp(cameraPitch, -limit, limit);
			lastMouseX = io.MousePos.x;
			lastMouseY = io.MousePos.y;
		}
	} else if (!ImGui::IsMouseDown(ImGuiMouseButton_Left)) {
		mouseLooking = false;
	}

	if (!io.WantCaptureKeyboard) {
		const Vec3 forward = cameraForward();
		const Vec3 right = normalize(cross(forward, vec3(0.0f, 1.0f, 0.0f)));
		Vec3 move{};
		if (ImGui::IsKeyDown(ImGuiKey_W)) {
			move = add(move, forward);
		}
		if (ImGui::IsKeyDown(ImGuiKey_S)) {
			move = sub(move, forward);
		}
		if (ImGui::IsKeyDown(ImGuiKey_D)) {
			move = add(move, right);
		}
		if (ImGui::IsKeyDown(ImGuiKey_A)) {
			move = sub(move, right);
		}
		if (ImGui::IsKeyDown(ImGuiKey_E)) {
			move.y += 1.0f;
		}
		if (ImGui::IsKeyDown(ImGuiKey_Q)) {
			move.y -= 1.0f;
		}
		if (dot(move, move) > 0.0f) {
			move = mul(normalize(move), 3.0f * dt);
			cameraPosition[0] += move.x;
			cameraPosition[1] += move.y;
			cameraPosition[2] += move.z;
		}
	}

	ImGui::SetNextWindowSize(ImVec2(440.0f, 760.0f), ImGuiCond_FirstUseEver);
	ImGui::Begin("Lab 4 - Shadows");
	ImGui::TextUnformatted("Look: left drag. Move: WASD, Q/E.");
	ImGui::TextUnformatted("Sun shadow is an orthographic depth map. Spot 0 uses a perspective map.");
	ImGui::Checkbox("Show light gizmos", &showLightGizmos);

	if (ImGui::CollapsingHeader("Shadow map", ImGuiTreeNodeFlags_DefaultOpen)) {
		ImGui::SliderFloat("Ortho coverage", &shadowOrthoExtent, 4.0f, 40.0f, "%.1f");
		const float area = shadowOrthoExtent * shadowOrthoExtent;
		ImGui::Text("Projection covers %.1f x %.1f (area %.1f)", shadowOrthoExtent, shadowOrthoExtent, area);
		ImGui::SliderFloat("Depth bias", &shadowDepthBias, 0.0f, 16.0f, "%.2f");
		ImGui::SliderFloat("Depth bias slope", &shadowDepthSlope, 0.0f, 16.0f, "%.2f");
	}

	if (ImGui::CollapsingHeader("Camera", ImGuiTreeNodeFlags_DefaultOpen)) {
		ImGui::DragFloat3("Position##camera", cameraPosition, 0.05f, -20.0f, 20.0f);
		ImGui::SliderAngle("Yaw", &cameraYaw, -180.0f, 180.0f);
		ImGui::SliderAngle("Pitch", &cameraPitch, -89.0f, 89.0f);
		ImGui::SliderFloat("Field of view", &cameraFov, 20.0f, 100.0f);
	}

	if (ImGui::CollapsingHeader("Ambient", ImGuiTreeNodeFlags_DefaultOpen)) {
		ImGui::ColorEdit3("Ambient color", ambientColor);
		ImGui::SliderFloat("Ambient intensity", &ambientIntensity, 0.0f, 1.0f);
		ImGui::TextUnformatted("Lower ambient to see the marble emissive veins.");
	}

	if (ImGui::CollapsingHeader("Directional light", ImGuiTreeNodeFlags_DefaultOpen)) {
		ImGui::DragFloat3("Direction", directionalDirection, 0.01f, -1.0f, 1.0f);
		ImGui::ColorEdit3("Directional color", directionalColor);
		ImGui::SliderFloat("Directional intensity", &directionalIntensity, 0.0f, 3.0f);
	}

	if (!objects.empty() && ImGui::CollapsingHeader("Sphere", ImGuiTreeNodeFlags_DefaultOpen)) {
		editObject(objects[0], true);
	}
	for (size_t i = 1; i < objects.size(); ++i) {
		if (ImGui::CollapsingHeader(objects[i].name)) {
			editObject(objects[i], false);
		}
	}

	if (ImGui::CollapsingHeader("Point lights")) {
		ImGui::BeginDisabled(pointLights.size() >= kMaxPointLights);
		if (ImGui::Button("Add point light")) {
			PointLight light{};
			light.position[0] = 0.0f;
			light.position[1] = 1.4f;
			light.position[2] = 0.0f;
			light.color[0] = 1.0f;
			light.color[1] = 1.0f;
			light.color[2] = 1.0f;
			light.intensity = 10.0f;
			pointLights.push_back(light);
		}
		ImGui::EndDisabled();

		for (int i = 0; i < static_cast<int>(pointLights.size()); ++i) {
			ImGui::PushID(i);
			ImGui::Separator();
			ImGui::Text("Point %d", i);
			if (ImGui::Button("Remove##point")) {
				pointLights.erase(pointLights.begin() + i);
				ImGui::PopID();
				break;
			}
			ImGui::DragFloat3("Position", pointLights[i].position, 0.02f, -8.0f, 8.0f);
			ImGui::ColorEdit3("Color", pointLights[i].color);
			ImGui::SliderFloat("Intensity", &pointLights[i].intensity, 0.0f, 80.0f);
			ImGui::PopID();
		}
	}

	if (ImGui::CollapsingHeader("Spot lights")) {
		ImGui::BeginDisabled(spotLights.size() >= kMaxSpotLights);
		if (ImGui::Button("Add spot light")) {
			SpotLight light{};
			light.position[0] = 0.0f;
			light.position[1] = 2.2f;
			light.position[2] = 0.0f;
			light.direction[0] = 0.0f;
			light.direction[1] = -1.0f;
			light.direction[2] = 0.0f;
			light.color[0] = 1.0f;
			light.color[1] = 1.0f;
			light.color[2] = 1.0f;
			light.intensity = 30.0f;
			light.innerAngle = 12.0f;
			light.outerAngle = 24.0f;
			spotLights.push_back(light);
		}
		ImGui::EndDisabled();

		for (int i = 0; i < static_cast<int>(spotLights.size()); ++i) {
			ImGui::PushID(1000 + i);
			ImGui::Separator();
			ImGui::Text("Spot %d", i);
			if (ImGui::Button("Remove##spot")) {
				spotLights.erase(spotLights.begin() + i);
				ImGui::PopID();
				break;
			}
			ImGui::DragFloat3("Position", spotLights[i].position, 0.02f, -8.0f, 8.0f);
			ImGui::DragFloat3("Direction", spotLights[i].direction, 0.02f, -5.0f, 5.0f);
			ImGui::ColorEdit3("Color", spotLights[i].color);
			ImGui::SliderFloat("Intensity", &spotLights[i].intensity, 0.0f, 80.0f);
			ImGui::SliderFloat("Inner angle", &spotLights[i].innerAngle, 1.0f, 70.0f);
			ImGui::SliderFloat("Outer angle", &spotLights[i].outerAngle, 1.0f, 80.0f);
			if (spotLights[i].outerAngle < spotLights[i].innerAngle) {
				spotLights[i].outerAngle = spotLights[i].innerAngle;
			}
			ImGui::PopID();
		}
	}

	ImGui::End();
}

void render(const graphics::internal::FrameData& fd)
{
	auto& context = graphics::internal::context;
	const float width = static_cast<float>(context.swapchain_extent.width);
	const float height = static_cast<float>(context.swapchain_extent.height);
	const float aspect = height > 0.0f ? width / height : 1.0f;

	const Vec3 eye = vec3(cameraPosition[0], cameraPosition[1], cameraPosition[2]);
	const Mat4 view = lookAt(eye, add(eye, cameraForward()), vec3(0.0f, 1.0f, 0.0f));
	const Mat4 projection = perspective(radians(cameraFov), aspect, 0.1f, 100.0f);
	const Mat4 viewProjection = multiply(projection, view);

	SceneUniform scene{};
	std::memcpy(scene.viewProjection, viewProjection.data, sizeof(scene.viewProjection));
	scene.cameraPosition[0] = cameraPosition[0];
	scene.cameraPosition[1] = cameraPosition[1];
	scene.cameraPosition[2] = cameraPosition[2];
	scene.cameraPosition[3] = 1.0f;
	packColor(ambientColor, ambientIntensity, scene.ambient);

	const Vec3 lightTravel = normalize(vec3(directionalDirection[0], directionalDirection[1], directionalDirection[2]));
	scene.directionalDirection[0] = lightTravel.x;
	scene.directionalDirection[1] = lightTravel.y;
	scene.directionalDirection[2] = lightTravel.z;
	packColor(directionalColor, directionalIntensity, scene.directionalColor);
	const Mat4 sunMatrix = directionalLightMatrix();
	const Mat4 spotMatrix = spotLightMatrix();
	std::memcpy(scene.lightViewProjection, sunMatrix.data, sizeof(scene.lightViewProjection));
	std::memcpy(scene.spotViewProjection, spotMatrix.data, sizeof(scene.spotViewProjection));
	scene.lightCounts[0] = static_cast<int32_t>(pointLights.size());
	scene.lightCounts[1] = static_cast<int32_t>(spotLights.size());
	upload(sceneBuffer, &scene, sizeof(scene));

	std::vector<GpuPointLight> gpuPoints(pointLights.size());
	for (size_t i = 0; i < pointLights.size(); ++i) {
		gpuPoints[i].position[0] = pointLights[i].position[0];
		gpuPoints[i].position[1] = pointLights[i].position[1];
		gpuPoints[i].position[2] = pointLights[i].position[2];
		gpuPoints[i].position[3] = 1.0f;
		packColor(pointLights[i].color, pointLights[i].intensity, gpuPoints[i].colorIntensity);
	}
	if (!gpuPoints.empty()) {
		upload(pointLightBuffer, gpuPoints.data(), gpuPoints.size() * sizeof(GpuPointLight));
	}

	std::vector<GpuSpotLight> gpuSpots(spotLights.size());
	for (size_t i = 0; i < spotLights.size(); ++i) {
		const Vec3 direction = normalize(vec3(spotLights[i].direction[0], spotLights[i].direction[1], spotLights[i].direction[2]));
		gpuSpots[i].position[0] = spotLights[i].position[0];
		gpuSpots[i].position[1] = spotLights[i].position[1];
		gpuSpots[i].position[2] = spotLights[i].position[2];
		gpuSpots[i].position[3] = 1.0f;
		gpuSpots[i].direction[0] = direction.x;
		gpuSpots[i].direction[1] = direction.y;
		gpuSpots[i].direction[2] = direction.z;
		packColor(spotLights[i].color, spotLights[i].intensity, gpuSpots[i].colorIntensity);
		gpuSpots[i].angles[0] = std::cos(radians(spotLights[i].innerAngle));
		gpuSpots[i].angles[1] = std::cos(radians(spotLights[i].outerAngle));
	}
	if (!gpuSpots.empty()) {
		upload(spotLightBuffer, gpuSpots.data(), gpuSpots.size() * sizeof(GpuSpotLight));
	}

	for (uint32_t i = 0; i < objects.size(); ++i) {
		writeModelUniform(i, objects[i]);
	}
	if (modelBuffer.allocation != VK_NULL_HANDLE) {
		vmaFlushAllocation(graphics::internal::context.allocator, modelBuffer.allocation, 0, VK_WHOLE_SIZE);
	}

	std::vector<LineVertex> coneLines;
	if (showLightGizmos) {
		coneLines = buildSpotCones();
		if (!coneLines.empty()) {
			upload(lineBuffer, coneLines.data(), coneLines.size() * sizeof(LineVertex));
		}
	}

	VkCommandBuffer commandBuffer = fd.command_buffer;
	VkCommandBufferBeginInfo beginInfo{};
	beginInfo.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO;
	beginInfo.flags = VK_COMMAND_BUFFER_USAGE_ONE_TIME_SUBMIT_BIT;
	vkBeginCommandBuffer(commandBuffer, &beginInfo);

	renderShadowMap(commandBuffer, directionalShadow, 0);
	renderShadowMap(commandBuffer, spotShadow, 1);

	VkClearValue clearValues[2]{};
	clearValues[0].color = {{0.02f, 0.025f, 0.03f, 1.0f}};
	clearValues[1].depthStencil = {1.0f, 0};

	VkRenderPassBeginInfo renderPassBegin{};
	renderPassBegin.sType = VK_STRUCTURE_TYPE_RENDER_PASS_BEGIN_INFO;
	renderPassBegin.renderPass = context.render_pass;
	renderPassBegin.framebuffer = fd.framebuffer;
	renderPassBegin.renderArea.extent = context.swapchain_extent;
	renderPassBegin.clearValueCount = 2;
	renderPassBegin.pClearValues = clearValues;
	vkCmdBeginRenderPass(commandBuffer, &renderPassBegin, VK_SUBPASS_CONTENTS_INLINE);

	VkViewport viewport{};
	viewport.width = width;
	viewport.height = height;
	viewport.minDepth = 0.0f;
	viewport.maxDepth = 1.0f;
	vkCmdSetViewport(commandBuffer, 0, 1, &viewport);

	VkRect2D scissor{};
	scissor.extent = context.swapchain_extent;
	vkCmdSetScissor(commandBuffer, 0, 1, &scissor);

	vkCmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_GRAPHICS, litPipeline);
	vkCmdBindDescriptorSets(commandBuffer, VK_PIPELINE_BIND_POINT_GRAPHICS, litPipelineLayout, 0, 1, &sceneSet, 0, nullptr);

	for (uint32_t i = 0; i < objects.size(); ++i) {
		const SceneObject& object = objects[i];
		const int materialIndex = std::clamp(object.material, 0, static_cast<int>(materials.size()) - 1);
		const uint32_t dynamicOffset = static_cast<uint32_t>(static_cast<VkDeviceSize>(i) * modelStride);
		vkCmdBindDescriptorSets(commandBuffer, VK_PIPELINE_BIND_POINT_GRAPHICS, litPipelineLayout, 1, 1, &materials[materialIndex].set, 1, &dynamicOffset);

		SamplingPush sampling{};
		sampling.time = elapsedTime;
		sampling.enabled = object.fancy;
		sampling.uvScale = fancyUvScale;
		sampling.pulse = fancyPulse;
		vkCmdPushConstants(commandBuffer, litPipelineLayout, VK_SHADER_STAGE_FRAGMENT_BIT, 0, sizeof(sampling), &sampling);
		drawIndexed(commandBuffer, meshFor(object.mesh));
	}

	if (showLightGizmos) {
		vkCmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_GRAPHICS, unlitMeshPipeline);
		for (const PointLight& light : pointLights) {
			drawUnlitSphere(commandBuffer, viewProjection,
							vec3(light.position[0], light.position[1], light.position[2]),
							0.08f, light.color);
		}
		for (const SpotLight& light : spotLights) {
			drawUnlitSphere(commandBuffer, viewProjection,
							vec3(light.position[0], light.position[1], light.position[2]),
							0.08f, light.color);
		}

		if (!coneLines.empty()) {
			vkCmdBindPipeline(commandBuffer, VK_PIPELINE_BIND_POINT_GRAPHICS, unlitLinePipeline);
			PushConstants push{};
			std::memcpy(push.mvp, viewProjection.data, sizeof(push.mvp));
			push.color[0] = 1.0f;
			push.color[1] = 1.0f;
			push.color[2] = 1.0f;
			push.color[3] = 1.0f;
			vkCmdPushConstants(commandBuffer, unlitPipelineLayout,
							   VK_SHADER_STAGE_VERTEX_BIT | VK_SHADER_STAGE_FRAGMENT_BIT,
							   0, sizeof(push), &push);
			VkDeviceSize offset = 0;
			vkCmdBindVertexBuffers(commandBuffer, 0, 1, &lineBuffer.buffer, &offset);
			vkCmdDraw(commandBuffer, static_cast<uint32_t>(coneLines.size()), 1, 0, 0);
		}
	}

	vkCmdEndRenderPass(commandBuffer);
	vkEndCommandBuffer(commandBuffer);
}

} // namespace application
