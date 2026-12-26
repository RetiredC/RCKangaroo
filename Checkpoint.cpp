// This file is a part of RCKangaroo software.
// License: GPLv3, see "LICENSE.TXT".

#include "Checkpoint.h"
#include <errno.h>
#include <limits.h>
#include <stddef.h>
#include <string.h>

#ifdef _WIN32
#include <Windows.h>
#include <io.h>
#define SEEK_FILE _fseeki64
#define TELL_FILE _ftelli64
#else
#include <unistd.h>
#define SEEK_FILE fseeko
#define TELL_FILE ftello
#endif

static const char CHECKPOINT_MAGIC[8] = {'R', 'C', 'K', 'C', 'P', '0', '1', 0};
static const u64 PREFIX_COUNT = 256ull * 256ull * 256ull;
static const u64 RECORD_SIZE = 32;

static u64 UpdatePayloadHash(u64 hash, const void* data, size_t size)
{
	const u8* bytes = (const u8*)data;
	for (size_t i = 0; i < size; ++i)
		hash = (hash ^ bytes[i]) * 1099511628211ull;
	return hash;
}

bool ReadCheckpointInfo(const char* path, CheckpointInfo& info, std::string& error)
{
	FILE* fp = fopen(path, "rb");
	if (!fp)
	{
		error = "Cannot open checkpoint";
		return false;
	}
	if (fread(&info, 1, sizeof(info), fp) != sizeof(info) ||
		memcmp(info.magic, CHECKPOINT_MAGIC, sizeof(CHECKPOINT_MAGIC)) != 0 ||
		info.version != 1 ||
		(info.mode != CHECKPOINT_SOLVE && info.mode != CHECKPOINT_TAMES))
	{
		error = "Invalid checkpoint header";
		fclose(fp);
		return false;
	}
	if (info.blockCount > (ULLONG_MAX - sizeof(info) - PREFIX_COUNT * 2) / RECORD_SIZE)
	{
		error = "Invalid checkpoint entry count";
		fclose(fp);
		return false;
	}
	const u64 expectedSize = sizeof(info) + PREFIX_COUNT * 2 + info.blockCount * RECORD_SIZE;
	if (SEEK_FILE(fp, 0, SEEK_END) != 0)
	{
		error = "Cannot inspect checkpoint size";
		fclose(fp);
		return false;
	}
	const auto size = TELL_FILE(fp);
	if (size < 0 || (u64)size != expectedSize || SEEK_FILE(fp, sizeof(info), SEEK_SET) != 0)
	{
		error = "Checkpoint file is truncated or has an invalid size";
		fclose(fp);
		return false;
	}
	u64 entries = 0;
	u64 position = sizeof(info);
	CheckpointInfo headerForHash = info;
	headerForHash.contentHash = 0;
	u64 hash = UpdatePayloadHash(14695981039346656037ull, &headerForHash, sizeof(headerForHash));
	u8 buffer[65536];
	for (u64 i = 0; i < PREFIX_COUNT; ++i)
	{
		u16 count;
		if (fread(&count, 1, sizeof(count), fp) != sizeof(count))
		{
			error = "Checkpoint list is truncated";
			fclose(fp);
			return false;
		}
		hash = UpdatePayloadHash(hash, &count, sizeof(count));
		entries += count;
		position += sizeof(count) + (u64)count * RECORD_SIZE;
		if (entries > info.blockCount || position > expectedSize)
		{
			error = "Checkpoint contains an invalid list";
			fclose(fp);
			return false;
		}
		size_t remaining = (size_t)count * RECORD_SIZE;
		while (remaining)
		{
			const size_t chunk = remaining < sizeof(buffer) ? remaining : sizeof(buffer);
			if (fread(buffer, 1, chunk, fp) != chunk)
			{
				error = "Checkpoint record is truncated";
				fclose(fp);
				return false;
			}
			hash = UpdatePayloadHash(hash, buffer, chunk);
			remaining -= chunk;
		}
	}
	const bool valid = entries == info.blockCount && position == expectedSize && hash == info.contentHash;
	fclose(fp);
	if (!valid)
		error = "Checkpoint entry count or checksum does not match its header";
	return valid;
}

bool SaveDatabaseAtomic(const char* path, TFastBase& db, std::string& error)
{
	std::string temp = std::string(path) + ".tmp";
	const bool checkpoint = memcmp(db.Header, CHECKPOINT_MAGIC, sizeof(CHECKPOINT_MAGIC)) == 0;
	u64 hash = 0;
	if (checkpoint)
		memset(db.Header + offsetof(CheckpointInfo, contentHash), 0, sizeof(hash));
	if (!db.SaveToFile(temp.c_str(), checkpoint ? &hash : NULL))
	{
		error = "Cannot write the temporary database file";
		remove(temp.c_str());
		return false;
	}
	if (checkpoint)
	{
		FILE* fp = fopen(temp.c_str(), "r+b");
		if (!fp || SEEK_FILE(fp, offsetof(CheckpointInfo, contentHash), SEEK_SET) != 0 ||
			fwrite(&hash, 1, sizeof(hash), fp) != sizeof(hash) || fflush(fp) != 0)
		{
			if (fp) fclose(fp);
			error = "Cannot finalize checkpoint checksum";
			remove(temp.c_str());
			return false;
		}
#ifdef _WIN32
		const bool committed = _commit(_fileno(fp)) == 0;
#else
		const bool committed = fsync(fileno(fp)) == 0;
#endif
		const bool closed = fclose(fp) == 0;
		if (!committed || !closed)
		{
			error = "Cannot commit checkpoint checksum";
			remove(temp.c_str());
			return false;
		}
	}
#ifdef _WIN32
	if (!MoveFileExA(temp.c_str(), path, MOVEFILE_REPLACE_EXISTING | MOVEFILE_WRITE_THROUGH))
#else
	if (rename(temp.c_str(), path) != 0)
#endif
	{
		error = "Cannot replace the database file";
		remove(temp.c_str());
		return false;
	}
	return true;
}
