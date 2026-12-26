// CPU-only persistence checks. This test never starts a GPU worker.

#include "Checkpoint.h"
#include <assert.h>
#include <filesystem>
#include <stddef.h>
#include <stdio.h>
#include <string.h>

static TFastBase db;

int main(int argc, char** argv)
{
	if (argc != 2)
		return 2;
	const char* path = argv[1];
	u8 record[35] = {};
	record[0] = 1;
	record[1] = 2;
	record[2] = 3;
	record[3] = 4;
	assert(db.FindOrAddDataBlock(record) == NULL);
	assert(db.GetBlockCnt() == 1);

	CheckpointInfo info = {};
	memcpy(info.magic, "RCKCP01", 7);
	info.version = 1;
	info.mode = CHECKPOINT_TAMES;
	info.range = 139;
	info.dp = 16;
	info.blockCount = 1;
	info.reserved[0] = CHECKPOINT_FLAG_INCOMPLETE_DPS;
	memcpy(db.Header, &info, sizeof(info));
	std::string error;
	assert(SaveDatabaseAtomic(path, db, error));
	CheckpointInfo loaded = {};
	assert(ReadCheckpointInfo(path, loaded, error));
	assert(loaded.blockCount == 1);
	assert((loaded.reserved[0] & CHECKPOINT_FLAG_INCOMPLETE_DPS) != 0);
	assert(loaded.contentHash != 0);
	db.Clear();
	assert(db.LoadFromFile(path));
	assert(db.GetBlockCnt() == 1);
	assert(db.FindDataBlock(record) != NULL);

	FILE* fp = fopen(path, "r+b");
	assert(fp);
	const long payloadOffset = 256 + (1 * 256 * 256 + 2 * 256 + 3) * 2 + 2;
	assert(fseek(fp, payloadOffset + 1, SEEK_SET) == 0);
	int value = fgetc(fp);
	assert(value != EOF);
	assert(fseek(fp, -1, SEEK_CUR) == 0);
	assert(fputc(value ^ 1, fp) != EOF);
	assert(fclose(fp) == 0);
	assert(!ReadCheckpointInfo(path, loaded, error));

	memcpy(db.Header, &info, sizeof(info));
	assert(SaveDatabaseAtomic(path, db, error));
	fp = fopen(path, "r+b");
	assert(fp);
	assert(fseek(fp, offsetof(CheckpointInfo, totalOps), SEEK_SET) == 0);
	value = fgetc(fp);
	assert(value != EOF);
	assert(fseek(fp, -1, SEEK_CUR) == 0);
	assert(fputc(value ^ 1, fp) != EOF);
	assert(fclose(fp) == 0);
	assert(!ReadCheckpointInfo(path, loaded, error));

	memcpy(db.Header, &info, sizeof(info));
	assert(SaveDatabaseAtomic(path, db, error));
	std::filesystem::resize_file(path, 256);
	assert(!ReadCheckpointInfo(path, loaded, error));
	assert(!db.LoadFromFile(path));
	assert(db.GetBlockCnt() == 0);

	memset(db.Header, 0, sizeof(db.Header));
	db.Header[0] = 139;
	assert(SaveDatabaseAtomic(path, db, error));
	assert(db.LoadFromFile(path));
	assert(db.Header[0] == 139);
	assert(db.GetBlockCnt() == 0);
	std::filesystem::remove(path);
	return 0;
}
