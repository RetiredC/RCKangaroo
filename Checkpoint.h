// This file is a part of RCKangaroo software.
// License: GPLv3, see "LICENSE.TXT".

#pragma once

#include "utils.h"
#include <string>

enum CheckpointMode : u32
{
	CHECKPOINT_SOLVE = 1,
	CHECKPOINT_TAMES = 2
};

static const u8 CHECKPOINT_FLAG_INCOMPLETE_DPS = 1;

#pragma pack(push, 1)
struct CheckpointInfo
{
	char magic[8];
	u32 version;
	u32 mode;
	u32 range;
	u32 dp;
	u64 totalOps;
	u64 blockCount;
	u64 maxDps;
	double maxFactor;
	double maxTotalOps;
	u8 target[64];
	u64 contentHash;
	u8 reserved[120];
};
#pragma pack(pop)

static_assert(sizeof(CheckpointInfo) == 256, "Checkpoint header must fit the DB header");

bool ReadCheckpointInfo(const char* path, CheckpointInfo& info, std::string& error);
bool SaveDatabaseAtomic(const char* path, TFastBase& db, std::string& error);
