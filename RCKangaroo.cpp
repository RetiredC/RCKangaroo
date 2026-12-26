// This file is a part of RCKangaroo software
// (c) 2024, RetiredCoder (RC)
// License: GPLv3, see "LICENSE.TXT" file
// https://github.com/RetiredC


#include <iostream>
#include <vector>
#include <atomic>
#include <cerrno>
#include <climits>
#include <cmath>
#include <csignal>
#include <cstring>
#include <cstdlib>
#include <string>

#include "cuda_runtime.h"
#include "cuda.h"

#include "defs.h"
#include "utils.h"
#include "GpuKang.h"
#include "Checkpoint.h"


EcJMP EcJumps1[JMP_CNT];
EcJMP EcJumps2[JMP_CNT];
EcJMP EcJumps3[JMP_CNT];

RCGpuKang* GpuKangs[MAX_GPU_CNT];
int GpuCnt;
volatile long ThrCnt;
volatile bool gSolved;

EcInt Int_HalfRange;
EcPoint Pnt_HalfRange;
EcPoint Pnt_NegHalfRange;
EcInt x32;
EcPoint Pntx32;
Ec ec;

CriticalSection csAddPoints;
u8* pPntList;
u8* pPntList2;
volatile int PntIndex;
TFastBase db;
EcPoint gPntToSolve;
EcInt gPrivKey;

volatile u64 TotalOps;
u32 TotalSolved;
u32 gTotalErrors;
u64 PntTotalOps;
u64 gDrainedOps;
bool IsBench;

u32 gDP;
u32 gRange;
EcInt gStart;
bool gStartSet;
EcPoint gPubKey;
u8 gGPUs_Mask[MAX_GPU_CNT];
char gTamesFileName[1024];
double gMax;
bool gGenMode; //tames generation mode
bool gIsOpsLimit;
bool gInterrupted;
u64 gMaxDps;
char gCheckpointFile[1024];
char gResumeFile[1024];
int gCheckpointMinutes;
CheckpointInfo gResumeInfo;
bool gHaveResumeInfo;
bool gFinalSaveFailed;
bool gRunFailed;
bool gWorkerStopTimedOut;
bool gTurboRequested;
bool gGenericRequested;
bool gIncompleteCheckpointLoaded;
std::atomic<bool> gCheckpointPause{false};
std::atomic<bool> gDpLossThisRun{false};
volatile sig_atomic_t gCheckpointRequested = 0;

static const u64 CHECKPOINT_PAUSE_TIMEOUT_MS = 30000;
static const u64 WORKER_STOP_TIMEOUT_MS = 30000;

#ifdef _WIN32
BOOL WINAPI CheckpointControlHandler(DWORD event)
{
	if (event == CTRL_C_EVENT || event == CTRL_BREAK_EVENT)
	{
		gCheckpointRequested = 1;
		return TRUE;
	}
	return FALSE;
}
#else
void CheckpointSignalHandler(int)
{
	gCheckpointRequested = 1;
}
#endif

#pragma pack(push, 1)
struct DBRec
{
	u8 x[12];
	u8 d[22];
	u8 type; //0 - tame, 1 - wild1, 2 - wild2
};
#pragma pack(pop)

void InitGpus()
{
	GpuCnt = 0;
	int gcnt = 0;
	cudaGetDeviceCount(&gcnt);
	if (gcnt > MAX_GPU_CNT)
		gcnt = MAX_GPU_CNT;

//	gcnt = 1; //dbg
	if (!gcnt)
		return;

	int drv, rt;
	cudaRuntimeGetVersion(&rt);
	cudaDriverGetVersion(&drv);
	char drvver[100];
	sprintf(drvver, "%d.%d/%d.%d", drv / 1000, (drv % 100) / 10, rt / 1000, (rt % 100) / 10);

	printf("CUDA devices: %d, CUDA driver/runtime: %s\r\n", gcnt, drvver);
	cudaError_t cudaStatus;
	for (int i = 0; i < gcnt; i++)
	{
		cudaStatus = cudaSetDevice(i);
		if (cudaStatus != cudaSuccess)
		{
			printf("cudaSetDevice for gpu %d failed!\r\n", i);
			continue;
		}

		if (!gGPUs_Mask[i])
			continue;

		cudaDeviceProp deviceProp;
		cudaGetDeviceProperties(&deviceProp, i);
		printf("GPU %d: %s, %.2f GB, %d CUs, cap %d.%d, PCI %d, L2 size: %d KB\r\n", i, deviceProp.name, ((float)(deviceProp.totalGlobalMem / (1024 * 1024))) / 1024.0f, deviceProp.multiProcessorCount, deviceProp.major, deviceProp.minor, deviceProp.pciBusID, deviceProp.l2CacheSize / 1024);
		int cm = deviceProp.major * 10 + deviceProp.minor;

		if (deviceProp.major < 6)
		{
			printf("GPU %d - not supported, skip\r\n", i);
			continue;
		}

		cudaSetDeviceFlags(cudaDeviceScheduleBlockingSync);

		GpuKangs[GpuCnt] = new RCGpuKang();
		GpuKangs[GpuCnt]->CudaIndex = i;
		GpuKangs[GpuCnt]->persistingL2CacheMaxSize = deviceProp.persistingL2CacheMaxSize;
		GpuKangs[GpuCnt]->mpCnt = deviceProp.multiProcessorCount;
		GpuKangs[GpuCnt]->JumperInd = GpuCnt;

		GpuKangs[GpuCnt]->Is5xxx = (cm == 120);
		const bool isStage10Target = (cm == 120) && deviceProp.multiProcessorCount == 170 &&
			strstr(deviceProp.name, "RTX 5090") != NULL;
		if (gGenericRequested)
		{
			GpuKangs[GpuCnt]->sm_inv_cnt = 0;
			printf("GPU %d: generic CUDA kernels selected.\r\n", i);
		}
		else if (cm == 120 && !isStage10Target && !gTurboRequested)
		{
			GpuKangs[GpuCnt]->sm_inv_cnt = 0;
			printf("GPU %d: generic CUDA kernels selected; use -turbo to test the stock sm120 cubin.\r\n", i);
		}
		else if ((cm != 89) && (cm != 120))
		{
			GpuKangs[GpuCnt]->sm_inv_cnt = 0;
			printf("GPU %d: use 3.x version of RCKangaroo to get better performance!\r\n", i);
		}
		else
		{
			GpuKangs[GpuCnt]->sm_inv_cnt = GpuKangs[GpuCnt]->Is5xxx ? (GpuKangs[GpuCnt]->mpCnt / 24) : (GpuKangs[GpuCnt]->mpCnt / 32);
			if (!GpuKangs[GpuCnt]->sm_inv_cnt)
				GpuKangs[GpuCnt]->sm_inv_cnt = 1;
			GpuKangs[GpuCnt]->UseStage10Cubin = isStage10Target;
			if (isStage10Target)
				printf("GPU %d: RTX 5090 Stage 10 turbo kernel is enabled; use -generic for fallback.\r\n", i);
			else
				printf("GPU %d: %sturbo kernel is enabled!\r\n", i, cm == 120 ? "experimental stock sm120 " : "");
		}
		GpuCnt++;
	}
	printf("Total GPUs for work: %d\r\n", GpuCnt);
}
#ifdef _WIN32
u32 __stdcall kang_thr_proc(void* data)
{
	RCGpuKang* Kang = (RCGpuKang*)data;
	Kang->Execute();
	Kang->WorkerDone.store(true, std::memory_order_release);
	InterlockedDecrement(&ThrCnt);
	return 0;
}
#else
void* kang_thr_proc(void* data)
{
	RCGpuKang* Kang = (RCGpuKang*)data;
	Kang->Execute();
	Kang->WorkerDone.store(true, std::memory_order_release);
	__sync_fetch_and_sub(&ThrCnt, 1);
	return 0;
}
#endif
void AddPointsToList(u32* data, int pnt_cnt, u32 KangCnt, u64 ops_cnt, int JumperInd)
{
	for (int i = 0; i < pnt_cnt; i++) //convert KangInd to KangType
	{
		u32* p = data + (GPU_DP_SIZE / 4) * i;
		u32 KangInd = p[10];
		p[10] = (KangInd < KangCnt / 3) ? TAME : WILD;

		//optional: restart kang after DP
		//GpuKangs[JumperInd]->ToRestartKangaroo(KangInd);
	}
	csAddPoints.Enter();
	PntTotalOps += ops_cnt;
	if (!pnt_cnt)
	{
		csAddPoints.Leave();
		return;
	}
	if (PntIndex + pnt_cnt >= MAX_CNT_LIST)
	{
		gDpLossThisRun.store(true, std::memory_order_release);
		csAddPoints.Leave();
		printf("DPs buffer overflow, some points lost, increase DP value!\r\n");
		return;
	}
	memcpy(pPntList + GPU_DP_SIZE * PntIndex, data, pnt_cnt * GPU_DP_SIZE);
	PntIndex += pnt_cnt;
	csAddPoints.Leave();
}

u64 ReadPointTotalOps()
{
	csAddPoints.Enter();
	u64 total = PntTotalOps;
	csAddPoints.Leave();
	return total;
}

bool Collision_SOTA(EcPoint& pnt, EcInt t, int TameType, EcInt w, int WildType, bool IsNeg)
{
	if (IsNeg)
		t.Neg();
	if (TameType == TAME)
	{
		gPrivKey = t;
		gPrivKey.Sub(w);
		EcInt sv = gPrivKey;
		EcPoint P = ec.MultiplyG(gPrivKey);
		if (P.IsEqual(pnt))
			return true;
		gPrivKey = sv;
		gPrivKey.Neg();
		P = ec.MultiplyG(gPrivKey);
		return P.IsEqual(pnt);
	}
	else
	{
		gPrivKey = t;
		gPrivKey.Sub(w);
		if (gPrivKey.data[4] >> 63)
			gPrivKey.Neg();
		gPrivKey.ShiftRight(1);
		EcInt sv = gPrivKey;
		EcPoint P = ec.MultiplyG(gPrivKey);
		if (P.IsEqual(pnt))
			return true;
		gPrivKey = sv;
		gPrivKey.Neg();
		P = ec.MultiplyG(gPrivKey);
		return P.IsEqual(pnt);
	}
}

void CheckNewPoints()
{
	csAddPoints.Enter();
	const u64 opsAtSwap = PntTotalOps;
	if (!PntIndex)
	{
		csAddPoints.Leave();
		gDrainedOps = opsAtSwap;
		return;
	}

	int cnt = PntIndex;
	memcpy(pPntList2, pPntList, GPU_DP_SIZE * cnt);
	PntIndex = 0;
	csAddPoints.Leave();

	for (int i = 0; i < cnt; i++)
	{
		DBRec nrec;
		u8* p = pPntList2 + i * GPU_DP_SIZE;
		memcpy(nrec.x, p, 12);
		memcpy(nrec.d, p + 16, 22);
		nrec.type = gGenMode ? TAME : p[40];

		DBRec* pref = (DBRec*)db.FindOrAddDataBlock((u8*)&nrec);
		if (gGenMode)
			continue;
		if (pref)
		{
			//in db we dont store first 3 bytes so restore them
			DBRec tmp_pref;
			memcpy(&tmp_pref, &nrec, 3);
			memcpy(((u8*)&tmp_pref) + 3, pref, sizeof(DBRec) - 3);
			pref = &tmp_pref;

			if (pref->type == nrec.type)
			{
				if (pref->type == TAME)
					continue;

				//if it's wild, we can find the key from the same type if distances are different
				if (*(u64*)pref->d == *(u64*)nrec.d)
					continue;
				//else
				//	ToLog("key found by same wild");
			}

			EcInt w, t;
			int TameType, WildType;
			if (pref->type != TAME)
			{
				memcpy(w.data, pref->d, sizeof(pref->d));
				if (pref->d[21] == 0xFF) memset(((u8*)w.data) + 22, 0xFF, 18);
				memcpy(t.data, nrec.d, sizeof(nrec.d));
				if (nrec.d[21] == 0xFF) memset(((u8*)t.data) + 22, 0xFF, 18);
				TameType = nrec.type;
				WildType = pref->type;
			}
			else
			{
				memcpy(w.data, nrec.d, sizeof(nrec.d));
				if (nrec.d[21] == 0xFF) memset(((u8*)w.data) + 22, 0xFF, 18);
				memcpy(t.data, pref->d, sizeof(pref->d));
				if (pref->d[21] == 0xFF) memset(((u8*)t.data) + 22, 0xFF, 18);
				TameType = TAME;
				WildType = nrec.type;
			}

			bool res = Collision_SOTA(gPntToSolve, t, TameType, w, WildType, false) || Collision_SOTA(gPntToSolve, t, TameType, w, WildType, true);
			if (!res)
			{
				printf("Collision Error\r\n");
				gTotalErrors++;
				continue;
			}
			gSolved = true;
			break;
		}
	}
	gDrainedOps = opsAtSwap;
}

void ShowStats(u64 tm_start, double exp_ops, double dp_val)
{
#ifdef DEBUG_MODE
	for (int i = 0; i <= MD_LEN; i++)
	{
		u64 val = 0;
		for (int j = 0; j < GpuCnt; j++)
		{
			val += GpuKangs[j]->dbg[i];
		}
		if (val)
			printf("Loop size %d: %llu\r\n", i, val);
	}
#endif

	int speed = GpuKangs[0]->GetStatsSpeed();
	for (int i = 1; i < GpuCnt; i++)
		speed += GpuKangs[i]->GetStatsSpeed();

	u64 est_dps_cnt = (gGenMode && gMaxDps) ? gMaxDps : (u64)(exp_ops / dp_val);
	double estimated_ops = (gGenMode && gMaxDps) ? (double)gMaxDps * dp_val : exp_ops;

	u64 sec = (GetTickCount64() - tm_start) / 1000;
	u64 days = sec / (3600 * 24);
	int hours = (int)(sec - days * (3600 * 24)) / 3600;
	int min = (int)(sec - days * (3600 * 24) - hours * 3600) / 60;
	 
	if (speed <= 0)
	{
		printf("%sSpeed: 0 MKeys/s, Err: %d, DPs: %lluK/%lluK, Time: %llud:%02dh:%02dm/ETA pending\r\n", gGenMode ? "GEN: " : (IsBench ? "BENCH: " : "MAIN: "), gTotalErrors, db.GetBlockCnt()/1000, est_dps_cnt/1000, days, hours, min);
		return;
	}
	u64 exp_sec = (u64)((estimated_ops / 1000000) / speed); //in sec
	u64 exp_days = exp_sec / (3600 * 24);
	int exp_hours = (int)(exp_sec - exp_days * (3600 * 24)) / 3600;
	int exp_min = (int)(exp_sec - exp_days * (3600 * 24) - exp_hours * 3600) / 60;
	printf("%sSpeed: %d MKeys/s, Err: %d, DPs: %lluK/%lluK, Time: %llud:%02dh:%02dm/%llud:%02dh:%02dm\r\n", gGenMode ? "GEN: " : (IsBench ? "BENCH: " : "MAIN: "), speed, gTotalErrors, db.GetBlockCnt()/1000, est_dps_cnt/1000, days, hours, min, exp_days, exp_hours, exp_min);
}

bool SaveCurrentCheckpoint(double maxTotalOps, bool bestEffort = false)
{
	const u64 blockCount = db.GetBlockCnt();
	const bool incomplete = gIncompleteCheckpointLoaded ||
		gDpLossThisRun.load(std::memory_order_acquire) ||
		db.HasAllocationError() || gRunFailed || bestEffort;
	if (!blockCount)
	{
		printf("Checkpoint skipped: no completed DP entries are available to save.%s\r\n",
			incomplete ? " Progress may be incomplete." : "");
		fflush(stdout);
		return true;
	}
	CheckpointInfo info = {};
	memcpy(info.magic, "RCKCP01", 7);
	info.version = 1;
	info.mode = gGenMode ? CHECKPOINT_TAMES : CHECKPOINT_SOLVE;
	info.range = gRange;
	info.dp = gDP;
	info.totalOps = bestEffort ? gDrainedOps : ReadPointTotalOps();
	info.blockCount = blockCount;
	info.maxDps = gMaxDps;
	info.maxFactor = gMax;
	info.maxTotalOps = maxTotalOps;
	if (incomplete)
		info.reserved[0] |= CHECKPOINT_FLAG_INCOMPLETE_DPS;
	if (!gGenMode)
		gPntToSolve.SaveToBuffer64(info.target);
	memcpy(db.Header, &info, sizeof(info));
	std::string error;
	if (!SaveDatabaseAtomic(gCheckpointFile, db, error))
	{
		printf("Checkpoint save failed: %s\r\n", error.c_str());
		return false;
	}
	if (incomplete)
		printf("INCOMPLETE host DP checkpoint saved: %s (%llu DPs). Lost or in-flight GPU points may be omitted.\r\n",
			gCheckpointFile, (unsigned long long)info.blockCount);
	else
		printf("Checkpoint saved: %s (%llu DPs)\r\n", gCheckpointFile, (unsigned long long)info.blockCount);
	fflush(stdout);
	return true;
}

bool PauseAndSaveCheckpoint(double maxTotalOps)
{
	gCheckpointPause.store(true, std::memory_order_release);
	const u64 waitStarted = GetTickCount64();
	for (;;)
	{
		CheckNewPoints();
		if (gSolved || gCheckpointRequested)
		{
			if (gCheckpointRequested)
				gInterrupted = true;
			gCheckpointPause.store(false, std::memory_order_release);
			return true;
		}
		bool ready = true;
		for (int i = 0; i < GpuCnt; ++i)
			if (!GpuKangs[i]->WorkerPaused.load(std::memory_order_acquire) &&
				!GpuKangs[i]->WorkerDone.load(std::memory_order_acquire))
				ready = false;
		if (ready)
			break;
		if (GetTickCount64() - waitStarted >= CHECKPOINT_PAUSE_TIMEOUT_MS)
		{
			printf("Periodic checkpoint pause timed out; stopping workers before a host DP snapshot.\r\n");
			gCheckpointPause.store(false, std::memory_order_release);
			return false;
		}
		Sleep(10);
	}
	CheckNewPoints();
	const bool saved = SaveCurrentCheckpoint(maxTotalOps);
	gCheckpointPause.store(false, std::memory_order_release);
	return saved;
}

bool SolvePoint(EcPoint PntToSolve, int Range, int DP, EcInt* pk_res)
{
	if ((Range < 32) || (Range > 180))
	{
		printf("Unsupported Range value (%d)!\r\n", Range);
		return false;
	}
	if ((DP < 14) || (DP > 32)) 
	{
		printf("Unsupported DP value (%d)!\r\n", DP);
		return false;
	}

	printf("\r\nSolving point: Range %d bits, DP %d, start...\r\n", Range, DP);
	double ops = 1.15 * pow(2.0, Range / 2.0);
	double dp_val = (double)(1ull << DP);
	u64 total_kangs = GpuKangs[0]->CalcKangCnt();
	for (int i = 1; i < GpuCnt; i++)
		total_kangs += GpuKangs[i]->CalcKangCnt();
	double path_single_kang = ops / total_kangs;
	double DPs_per_kang = path_single_kang / dp_val;
	printf("Estimated DPs per kangaroo (ideal): %.2f.%s\r\n", DPs_per_kang, (DPs_per_kang < 5) ? " DP overhead is big, use less DP value if possible!" : "");

	if (DPs_per_kang < 0.001)
		DPs_per_kang = 0.001;
	double K = 1.15 + (0.07 + 0.76 / sqrt(DPs_per_kang)) / (1 + 0.30 * DPs_per_kang); //real K with DP overhead. Empirical formula.
	printf("Estimated K with DP overhead: %.2f (DP overhead is about %d%%)\r\n", K, int(0.5 + 100 * (K / 1.15 - 1.0)) );
	ops = K * pow(2.0, Range / 2.0);

	double ram = (32 + 4 + 4) * ops / dp_val; //+4 for grow allocation and memory fragmentation
	ram += sizeof(TListRec) * 256 * 256 * 256; //3byte-prefix table
	ram /= (1024 * 1024 * 1024); //GB
	printf("SOTA v2 method, estimated ops: 2^%.3f, RAM for DPs: %.3f GB.\r\n", log2(ops), ram);
	gIsOpsLimit = false;
	gInterrupted = false;
	double MaxTotalOps = 0.0;
	if (gMax > 0)
	{
		MaxTotalOps = gMax * ops;
		if (gHaveResumeInfo && gResumeInfo.maxFactor == gMax && gResumeInfo.maxTotalOps > 0)
			MaxTotalOps = gResumeInfo.maxTotalOps;
		double ram_max = (32 + 4 + 4) * MaxTotalOps / dp_val; //+4 for grow allocation and memory fragmentation
		ram_max += sizeof(TListRec) * 256 * 256 * 256; //3byte-prefix table
		ram_max /= (1024 * 1024 * 1024); //GB
		printf("Max allowed number of ops: 2^%.3f, max RAM for DPs: %.3f GB\r\n", log2(MaxTotalOps), ram_max);
	}



	memset(db.Header, 0, sizeof(db.Header));
	if (gHaveResumeInfo)
	{
		u8 target[64] = {};
		if (!gGenMode)
			PntToSolve.SaveToBuffer64(target);
		if (gResumeInfo.mode != (gGenMode ? CHECKPOINT_TAMES : CHECKPOINT_SOLVE) ||
			gResumeInfo.range != (u32)Range || gResumeInfo.dp != (u32)DP ||
			memcmp(gResumeInfo.target, target, sizeof(target)) != 0)
		{
			printf("Checkpoint does not match this search\r\n");
			gRunFailed = true;
			return false;
		}
		if (!db.LoadFromFile(gResumeFile) ||
			memcmp(db.Header, &gResumeInfo, sizeof(gResumeInfo)) != 0 ||
			db.GetBlockCnt() != gResumeInfo.blockCount)
		{
			db.Clear();
			printf("Checkpoint load failed\r\n");
			gRunFailed = true;
			return false;
		}
		printf("Checkpoint loaded: %llu DPs, %llu cumulative ops\r\n",
			(unsigned long long)db.GetBlockCnt(), (unsigned long long)gResumeInfo.totalOps);
		gIncompleteCheckpointLoaded = (gResumeInfo.reserved[0] & CHECKPOINT_FLAG_INCOMPLETE_DPS) != 0;
		if (gIncompleteCheckpointLoaded)
			printf("WARNING: resumed checkpoint is INCOMPLETE; previously lost DPs cannot be recovered.\r\n");
	}
	else if (!gGenMode && gTamesFileName[0])
	{
		printf("load tames...\r\n");
		if (db.LoadFromFile(gTamesFileName))
		{
			printf("tames loaded\r\n");
			if (db.Header[0] != gRange || memcmp(db.Header, "RCKCP01", 7) == 0)
			{
				printf("loaded tames have different range\r\n");
				db.Clear();
				gRunFailed = true;
				return false;
			}
		}
		else
		{
			printf("tames loading failed\r\n");
			gRunFailed = true;
			return false;
		}
	}

	SetRndSeed(0); //use same seed to make tames from file compatible
	PntTotalOps = gHaveResumeInfo ? gResumeInfo.totalOps : 0;
	gDrainedOps = PntTotalOps;
	PntIndex = 0;
//prepare jumps
	EcInt minjump, t;
	minjump.Set(1);
	minjump.ShiftLeft(Range / 2 + 3);
	for (int i = 0; i < JMP_CNT; i++)
	{
		EcJumps1[i].dist = minjump;
		t.RndMax(minjump);
		EcJumps1[i].dist.Add(t);
		EcJumps1[i].dist.data[0] &= 0xFFFFFFFFFFFFFFFE; //must be even
		EcJumps1[i].p = ec.MultiplyG(EcJumps1[i].dist);
	}

	minjump.Set(1);
	minjump.ShiftLeft(Range - 10); //large jumps for L1S2 loops. Must be almost RANGE_BITS
	for (int i = 0; i < JMP_CNT; i++)
	{
		EcJumps2[i].dist = minjump;
		t.RndMax(minjump);
		EcJumps2[i].dist.Add(t);
		EcJumps2[i].dist.data[0] &= 0xFFFFFFFFFFFFFFFE; //must be even
		EcJumps2[i].p = ec.MultiplyG(EcJumps2[i].dist);
	}

	minjump.Set(1);
	minjump.ShiftLeft(Range - 10 - 2); //large jumps for loops >2
	for (int i = 0; i < JMP_CNT; i++)
	{
		EcJumps3[i].dist = minjump;
		t.RndMax(minjump);
		EcJumps3[i].dist.Add(t);
		EcJumps3[i].dist.data[0] &= 0xFFFFFFFFFFFFFFFE; //must be even
		EcJumps3[i].p = ec.MultiplyG(EcJumps3[i].dist);
	}
	SetRndSeed(GetTickCount64());

	Int_HalfRange.Set(1);
	Int_HalfRange.ShiftLeft(Range - 1);
	Pnt_HalfRange = ec.MultiplyG(Int_HalfRange);
	Pnt_NegHalfRange = Pnt_HalfRange;
	Pnt_NegHalfRange.y.NegModP();
	gPntToSolve = PntToSolve;

//prepare GPUs
	for (int i = 0; i < GpuCnt; i++)
		if (!GpuKangs[i]->Prepare(PntToSolve, Range, DP, EcJumps1, EcJumps2, EcJumps3))
		{
			GpuKangs[i]->Failed = true;
			printf("GPU %d Prepare failed\r\n", GpuKangs[i]->CudaIndex);
		}

	u64 tm0 = GetTickCount64();
	printf("GPUs started...\r\n");
	fflush(stdout);

#ifdef _WIN32
	HANDLE thr_handles[MAX_GPU_CNT];
#else
	pthread_t thr_handles[MAX_GPU_CNT];
#endif
	bool launched[MAX_GPU_CNT] = {};

	u32 ThreadID;
	gSolved = false;
	ThrCnt = GpuCnt;
	for (int i = 0; i < GpuCnt; i++)
	{
#ifdef _WIN32
		thr_handles[i] = (HANDLE)_beginthreadex(NULL, 0, kang_thr_proc, (void*)GpuKangs[i], 0, &ThreadID);
		launched[i] = thr_handles[i] != NULL;
#else
		launched[i] = pthread_create(&thr_handles[i], NULL, kang_thr_proc, (void*)GpuKangs[i]) == 0;
#endif
		if (!launched[i])
		{
			GpuKangs[i]->WorkerDone.store(true, std::memory_order_release);
			GpuKangs[i]->ReleasePrepared();
			gTotalErrors++;
			printf("GPU %d worker thread could not start\r\n", GpuKangs[i]->CudaIndex);
#ifdef _WIN32
			InterlockedDecrement(&ThrCnt);
#else
			__sync_fetch_and_sub(&ThrCnt, 1);
#endif
		}
	}

	u64 tm_stats = GetTickCount64();
	u64 tm_checkpoint = tm_stats;
	while (!gSolved)
	{
		CheckNewPoints();
		Sleep(10);
		if (db.HasAllocationError())
		{
			gInterrupted = true;
			gRunFailed = true;
			printf("DP database allocation failed; stopping for checkpoint...\r\n");
			break;
		}
		if (gDpLossThisRun.load(std::memory_order_acquire))
		{
			gRunFailed = true;
			printf("DP loss detected; stopping to save an INCOMPLETE checkpoint.\r\n");
			fflush(stdout);
			break;
		}
		if (gCheckpointRequested)
		{
			gInterrupted = true;
			printf("Interrupt requested; stopping for checkpoint...\r\n");
			fflush(stdout);
			break;
		}
		if (GetTickCount64() - tm_stats > 10 * 1000)
		{
			ShowStats(tm0, ops, dp_val);
			tm_stats = GetTickCount64();
		}
		if (!gSolved && gCheckpointFile[0] && gCheckpointMinutes > 0 &&
			GetTickCount64() - tm_checkpoint >= (u64)gCheckpointMinutes * 60000ull)
		{
			const bool saved = PauseAndSaveCheckpoint(MaxTotalOps);
			if (gInterrupted || gSolved)
				break;
			if (!saved)
			{
				gRunFailed = true;
				printf("Periodic checkpoint failed; stopping the search\r\n");
				break;
			}
			tm_checkpoint = GetTickCount64();
		}
		if (gGenMode && gMaxDps && db.GetBlockCnt() >= gMaxDps)
		{
			gIsOpsLimit = true;
			printf("TAME DP target reached\r\n");
			break;
		}

		if ((MaxTotalOps > 0.0) && (ReadPointTotalOps() > MaxTotalOps))
		{
			gIsOpsLimit = true;
			printf("Operations limit reached\r\n");
			break;
		}
		if (ThrCnt == 0)
		{
			printf("All GPU workers stopped before the search completed\r\n");
			gRunFailed = true;
			break;
		}
	}

	printf("Stopping work ...\r\n");
	fflush(stdout);
	for (int i = 0; i < GpuCnt; i++)
		GpuKangs[i]->Stop();
	const u64 stopStarted = GetTickCount64();
	while (ThrCnt && GetTickCount64() - stopStarted < WORKER_STOP_TIMEOUT_MS)
	{
		CheckNewPoints();
		Sleep(10);
	}
	gWorkerStopTimedOut = ThrCnt != 0;
	CheckNewPoints();
	if (gDpLossThisRun.load(std::memory_order_acquire) || db.HasAllocationError())
		gRunFailed = true;
	if (gWorkerStopTimedOut)
	{
		gRunFailed = true;
		printf("GPU worker did not stop within %llu seconds; saving the available host DPs. In-flight GPU points may be omitted.\r\n",
			(unsigned long long)(WORKER_STOP_TIMEOUT_MS / 1000));
		fflush(stdout);
	}
	else
	{
		for (int i = 0; i < GpuCnt; i++)
		{
			if (!launched[i])
				continue;
#ifdef _WIN32
			CloseHandle(thr_handles[i]);
#else
			pthread_join(thr_handles[i], NULL);
#endif
		}
	}

	if (gSolved)
	{
		K = (double)ReadPointTotalOps() / pow(2.0, Range / 2.0);
		printf("Point solved, K: %.3f (with DP and GPU overheads)\r\n\r\n", K);
		if (!gWorkerStopTimedOut)
			db.Clear();
		*pk_res = gPrivKey;
		return true;
	}
	if (gIsOpsLimit || gInterrupted || gRunFailed)
	{
		if (gGenMode && gIsOpsLimit)
		{
			printf("saving tames...\r\n");
			memset(db.Header, 0, sizeof(db.Header));
			db.Header[0] = gRange; 
			std::string error;
			if (SaveDatabaseAtomic(gTamesFileName, db, error))
			{
				if (gIncompleteCheckpointLoaded || gDpLossThisRun.load(std::memory_order_acquire) ||
					db.HasAllocationError() || gRunFailed || gWorkerStopTimedOut)
					printf("TAME file saved from an INCOMPLETE DP search; some points may be missing.\r\n");
				else
					printf("tames saved\r\n");
			}
			else
			{
				printf("tames saving failed: %s\r\n", error.c_str());
				gFinalSaveFailed = true;
			}
		}
		if (gCheckpointFile[0])
		{
			const int attempts = gWorkerStopTimedOut ? 3 : 1;
			bool saved = false;
			for (int attempt = 1; attempt <= attempts; ++attempt)
			{
				if (SaveCurrentCheckpoint(MaxTotalOps, gWorkerStopTimedOut))
				{
					saved = true;
					break;
				}
				if (attempt < attempts)
				{
					printf("Retrying host DP snapshot (%d/%d)...\r\n", attempt + 1, attempts);
					Sleep(1000);
				}
			}
			if (!saved)
			{
				gFinalSaveFailed = true;
				printf("CHECKPOINT SAVE FAILED; CURRENT HOST DPs WERE NOT SAVED.\r\n");
			}
		}
		else if (gWorkerStopTimedOut)
		{
			if (db.GetBlockCnt())
				printf("NO CHECKPOINT PATH; CURRENT HOST DPs WERE NOT SAVED.\r\n");
			else
				printf("No completed DP entries exist; no checkpoint was created.\r\n");
		}
		if (!gWorkerStopTimedOut)
			db.Clear();
		return false;
	}
	db.Clear();
	return false;
}

bool ParseCommandLine(int argc, char* argv[])
{
	int ci = 1;
	while (ci < argc)
	{
		char* argument = argv[ci];
		ci++;
		if (strcmp(argument, "-gpu") == 0)
		{
			if (ci >= argc)
			{
				printf("error: missed value after -gpu option\r\n");
				return false;
			}
			char* gpus = argv[ci];
			ci++;
			memset(gGPUs_Mask, 0, sizeof(gGPUs_Mask));
			for (int i = 0; i < (int)strlen(gpus); i++)
			{
				if ((gpus[i] < '0') || (gpus[i] > '9'))
				{
					printf("error: invalid value for -gpu option\r\n");
					return false;
				}
				gGPUs_Mask[gpus[i] - '0'] = 1;
			}
		}
		else
		if (strcmp(argument, "-turbo") == 0)
		{
			gTurboRequested = true;
		}
		else
		if (strcmp(argument, "-generic") == 0)
		{
			gGenericRequested = true;
		}
		else
		if (strcmp(argument, "-dp") == 0)
		{
			if (ci >= argc)
				return false;
			int val = atoi(argv[ci]);
			ci++;
			if ((val < 14) || (val > 60))
			{
				printf("error: invalid value for -dp option\r\n");
				return false;
			}
			gDP = val;
		}
		else
		if (strcmp(argument, "-range") == 0)
		{
			if (ci >= argc)
				return false;
			int val = atoi(argv[ci]);
			ci++;
			if ((val < 32) || (val > 170))
			{
				printf("error: invalid value for -range option\r\n");
				return false;
			}
			gRange = val;
		}
		else
		if (strcmp(argument, "-start") == 0)
		{	
			if (ci >= argc)
				return false;
			if (!gStart.SetHexStr(argv[ci]))
			{
				printf("error: invalid value for -start option\r\n");
				return false;
			}
			ci++;
			gStartSet = true;
		}
		else
		if (strcmp(argument, "-pubkey") == 0)
		{
			if (ci >= argc)
				return false;
			if (!gPubKey.SetHexStr(argv[ci]))
			{
				printf("error: invalid value for -pubkey option\r\n");
				return false;
			}
			ci++;
		}
		else
		if (strcmp(argument, "-tames") == 0)
		{
			if (ci >= argc || !argv[ci][0] || strlen(argv[ci]) >= sizeof(gTamesFileName))
				return false;
			strcpy(gTamesFileName, argv[ci]);
			ci++;
		}
		else
		if (strcmp(argument, "-max") == 0)
		{
			if (ci >= argc)
				return false;
			double val = atof(argv[ci]);
			ci++;
			if (!std::isfinite(val) || val < 0.001)
			{
				printf("error: invalid value for -max option\r\n");
				return false;
			}
			gMax = val;
		}
		else
		if (strcmp(argument, "-max-dps") == 0)
		{
			if (ci >= argc)
				return false;
			for (const char* digit = argv[ci]; *digit; ++digit)
				if (*digit < '0' || *digit > '9')
				{
					printf("error: invalid value for -max-dps\r\n");
					return false;
				}
			char* end = NULL;
			errno = 0;
			unsigned long long value = strtoull(argv[ci++], &end, 10);
			if (errno || !end || *end || !value)
			{
				printf("error: invalid value for -max-dps\r\n");
				return false;
			}
			gMaxDps = (u64)value;
		}
		else
		if (strcmp(argument, "-checkpoint") == 0 || strcmp(argument, "-resume") == 0)
		{
			if (ci >= argc || !argv[ci][0])
			{
				printf("error: %s requires a checkpoint file path\r\n", argument);
				return false;
			}
			if (strlen(argv[ci]) >= sizeof(gCheckpointFile))
			{
				printf("error: checkpoint file path is too long\r\n");
				return false;
			}
			strcpy(strcmp(argument, "-resume") == 0 ? gResumeFile : gCheckpointFile, argv[ci++]);
		}
		else
		if (strcmp(argument, "-checkpoint-hours") == 0 || strcmp(argument, "-checkpoint-minutes") == 0)
		{
			if (ci >= argc)
				return false;
			char* end = NULL;
			long value = strtol(argv[ci++], &end, 10);
			const bool hours = strcmp(argument, "-checkpoint-hours") == 0;
			if (!end || *end || value < 0 || value > (hours ? 8760 : 525600))
			{
				printf("error: invalid checkpoint interval\r\n");
				return false;
			}
			gCheckpointMinutes = (int)(hours ? value * 60 : value);
		}
		else
		{
			printf("error: unknown option %s\r\n", argument);
			return false;
		}
	}
	if (gTurboRequested && gGenericRequested)
	{
		printf("error: -turbo and -generic cannot be combined\r\n");
		return false;
	}
	if (gResumeFile[0])
	{
		std::string error;
		if (!ReadCheckpointInfo(gResumeFile, gResumeInfo, error))
		{
			printf("error: cannot resume: %s\r\n", error.c_str());
			return false;
		}
		gHaveResumeInfo = true;
		if (!gRange)
			gRange = gResumeInfo.range;
		if (!gDP)
			gDP = gResumeInfo.dp;
		if (!gMax)
			gMax = gResumeInfo.maxFactor;
		if (!gMaxDps)
			gMaxDps = gResumeInfo.maxDps;
		gGenMode = gResumeInfo.mode == CHECKPOINT_TAMES;
		if (!gCheckpointFile[0])
			strcpy(gCheckpointFile, gResumeFile);
		if (gGenMode && (!gTamesFileName[0] || !gPubKey.x.IsZero()))
		{
			printf("error: TAME checkpoint resume requires -tames <final-file> and no -pubkey\r\n");
			return false;
		}
		if (gGenMode && IsFileExist(gTamesFileName))
		{
			printf("error: final TAME file already exists; choose a different -tames path to resume\r\n");
			return false;
		}
		if (!gGenMode && (gPubKey.x.IsZero() || gTamesFileName[0]))
		{
			printf("error: solve checkpoint resume requires -pubkey and cannot combine with -tames\r\n");
			return false;
		}
	}
	else if (gTamesFileName[0] && !IsFileExist(gTamesFileName))
	{
		if (!gPubKey.x.IsZero())
		{
			printf("error: TAME generation cannot combine with -pubkey\r\n");
			return false;
		}
		if (gMax == 0.0 && !gMaxDps)
		{
			printf("error: specify -max or -max-dps to generate tames\r\n");
			return false;
		}
		gGenMode = true;
	}
	if (!gPubKey.x.IsZero() && !gGenMode)
		if (!gStartSet || !gRange || !gDP)
		{
			printf("error: you must also specify -dp, -range and -start options\r\n");
			return false;
		}
	if (gHaveResumeInfo && (gResumeInfo.range != gRange || gResumeInfo.dp != gDP))
	{
		printf("error: checkpoint range or DP does not match command line\r\n");
		return false;
	}
	if (gMaxDps && !gGenMode)
	{
		printf("error: -max-dps applies only to TAME generation\r\n");
		return false;
	}
	if ((gCheckpointFile[0] || gResumeFile[0]) && gPubKey.x.IsZero() && !gGenMode)
	{
		printf("error: checkpoints are not supported in benchmark mode\r\n");
		return false;
	}
	if (gGenMode && !gCheckpointFile[0])
	{
		if (strlen(gTamesFileName) + strlen(".checkpoint") >= sizeof(gCheckpointFile))
			return false;
		sprintf(gCheckpointFile, "%s.checkpoint", gTamesFileName);
	}
	if (gCheckpointFile[0] && gTamesFileName[0] &&
		strcmp(gCheckpointFile, gTamesFileName) == 0)
	{
		printf("error: checkpoint and TAME file paths must differ\r\n");
		return false;
	}
	if (gCheckpointFile[0] && IsFileExist(gCheckpointFile) &&
		(!gResumeFile[0] || strcmp(gCheckpointFile, gResumeFile) != 0))
	{
		printf("error: checkpoint file already exists; use -resume to preserve its progress\r\n");
		return false;
	}
	return true;
}

void PrintCommandLineHelp()
{
	printf("Usage: RCKangaroo.exe -gpu 0 -dp <bits> -range <bits> -start <hex> -pubkey <hex> [options]\r\n");
	printf("       RCKangaroo.exe -help\r\n\r\n");
	printf("Options:\r\n");
	printf("  -gpu <ids>                 GPU indices (default: all available GPUs)\r\n");
	printf("  -turbo                     Enable stock turbo on other sm120 GPUs (desktop RTX 5090 uses Stage 10)\r\n");
	printf("  -generic                   Use generic CUDA kernels instead of turbo\r\n");
	printf("  -dp <bits>                 Distinguished point bits (14..60)\r\n");
	printf("  -range <bits>              Search range (32..170)\r\n");
	printf("  -start <hex>               Search start offset\r\n");
	printf("  -pubkey <hex>              Public key; omit for benchmark mode\r\n");
	printf("  -tames <file>              Load or generate a reusable TAME file\r\n");
	printf("  -max <factor>              Cumulative operation limit\r\n");
	printf("  -max-dps <count>           TAME generation DP limit\r\n");
	printf("  -checkpoint <file>         Save periodic and Ctrl+C DP-table checkpoints\r\n");
	printf("  -resume <file>             Resume a DP-table checkpoint\r\n");
	printf("  -checkpoint-minutes <n>   Checkpoint interval (default: 15; 0 disables periodic saves)\r\n");
	printf("  -checkpoint-hours <n>     Checkpoint interval in hours\r\n");
}

int main(int argc, char* argv[])
{
#ifdef _DEBUG	
	_CrtSetDbgFlag(_CRTDBG_ALLOC_MEM_DF | _CRTDBG_LEAK_CHECK_DF);
#endif

	printf("********************************************************************************\r\n");
	printf("*                  RCKangaroo v4.0 (c) 2024-2026 RetiredCoder                  *\r\n");
	printf("********************************************************************************\r\n\r\n");

	printf("This software is free and open-source: https://github.com/RetiredC\r\n");
	printf("It demonstrates fast GPU implementation of SOTA v2 Kangaroo method for solving ECDLP\r\n");
	printf("This version is optimized for 4xxx and 5xxx cards, for older cards use previous versions for best performance!\r\n");
#ifdef _WIN32
	printf("Windows version\r\n");
#else
	printf("Linux version\r\n");
#endif

#ifdef DEBUG_MODE
	printf("DEBUG MODE\r\n\r\n");
#endif
	if (argc == 2 && (strcmp(argv[1], "-help") == 0 || strcmp(argv[1], "--help") == 0))
	{
		PrintCommandLineHelp();
		return 0;
	}

	InitEc();
	SetRndSeed(GetTickCount64());
	gDP = 0;
	gRange = 0;
	gStartSet = false;
	gTamesFileName[0] = 0;
	gMax = 0.0;
	gMaxDps = 0;
	gGenMode = false;
	gIsOpsLimit = false;
	gInterrupted = false;
	gCheckpointFile[0] = 0;
	gResumeFile[0] = 0;
	gCheckpointMinutes = 15;
	gHaveResumeInfo = false;
	gFinalSaveFailed = false;
	gRunFailed = false;
	gWorkerStopTimedOut = false;
	gIncompleteCheckpointLoaded = false;
	gDpLossThisRun.store(false, std::memory_order_release);
	gTurboRequested = false;
	gGenericRequested = false;
	gCheckpointRequested = 0;
	memset(gGPUs_Mask, 1, sizeof(gGPUs_Mask));
	if (!ParseCommandLine(argc, argv))
		return 1;
	if (gCheckpointFile[0])
	{
#ifdef _WIN32
		if (!SetConsoleCtrlHandler(NULL, FALSE) ||
			!SetConsoleCtrlHandler(CheckpointControlHandler, TRUE))
#else
		if (signal(SIGINT, CheckpointSignalHandler) == SIG_ERR ||
			signal(SIGTERM, CheckpointSignalHandler) == SIG_ERR)
#endif
		{
			printf("Cannot install checkpoint interrupt handler\r\n");
			return 1;
		}
	}

	InitGpus();

	if (!GpuCnt)
	{
		printf("No supported GPUs detected, exit\r\n");
		return 0;
	}

	pPntList = (u8*)malloc(MAX_CNT_LIST * GPU_DP_SIZE);
	pPntList2 = (u8*)malloc(MAX_CNT_LIST * GPU_DP_SIZE);
	TotalOps = 0;
	TotalSolved = 0;
	gTotalErrors = 0;
	IsBench = gPubKey.x.IsZero();

	if (!IsBench && !gGenMode)
	{
		printf("\r\nMAIN MODE\r\n\r\n");
		EcPoint PntToSolve, PntOfs;
		EcInt pk, pk_found;

		PntToSolve = gPubKey;
		if (!gStart.IsZero())
		{
			PntOfs = ec.MultiplyG(gStart);
			PntOfs.y.NegModP();
			PntToSolve = ec.AddPoints(PntToSolve, PntOfs);
		}
		x32.Set(1);
		x32.ShiftLeft(gRange - 5);
		Pntx32 = ec.MultiplyG(x32);
		PntToSolve = ec.AddPoints(PntToSolve, Pntx32); //for smooth edges

		char sx[100], sy[100];
		gPubKey.x.GetHexStr(sx);
		gPubKey.y.GetHexStr(sy);
		printf("Solving public key\r\nX: %s\r\nY: %s\r\n", sx, sy);
		gStart.GetHexStr(sx);
		printf("Offset: %s\r\n", sx);

		if (!SolvePoint(PntToSolve, gRange, gDP, &pk_found))
		{
			if (!gIsOpsLimit && !gInterrupted)
				printf("FATAL ERROR: SolvePoint failed\r\n");
			goto label_end;
		}
		pk_found.AddModP(gStart);
		pk_found.Sub(x32);
		EcPoint tmp = ec.MultiplyG(pk_found);
		if (!tmp.IsEqual(gPubKey))
		{
			printf("FATAL ERROR: SolvePoint found incorrect key\r\n");
			goto label_end;
		}
		//happy end
		char s[100];
		pk_found.GetHexStr(s);
		printf("\r\nPRIVATE KEY: %s\r\n\r\n", s);
		FILE* fp = fopen("RESULTS.TXT", "a");
		if (fp)
		{
			fprintf(fp, "PRIVATE KEY: %s\n", s);
			fclose(fp);
		}
		else //we cannot save the key, show error and wait forever so the key is displayed
		{
			printf("WARNING: Cannot save the key to RESULTS.TXT!\r\n");
			while (1)
				Sleep(100);
		}
	}
	else
	{
		if (gGenMode)
			printf("\r\nTAMES GENERATION MODE\r\n");
		else
			printf("\r\nBENCHMARK MODE\r\n");

		//solve points, show K
		while (1)
		{
			EcInt pk, pk_found;
			EcPoint PntToSolve;

			if (!gRange)
				gRange = 78;
			if (!gDP)
				gDP = 16;

			x32.Set(1);
			x32.ShiftLeft(gRange - 5);
			//generate random pk
			pk.RndBits(gRange);
			pk.Add(x32); //for smooth edges
			PntToSolve = ec.MultiplyG(pk);

			if (!SolvePoint(PntToSolve, gRange, gDP, &pk_found))
			{
				if (!gIsOpsLimit && !gInterrupted)
					printf("FATAL ERROR: SolvePoint failed\r\n");
				break;
			}
			pk.Sub(x32); //restore
			pk_found.Sub(x32);
			if (!pk_found.IsEqual(pk))
			{
				printf("FATAL ERROR: Found key is wrong!\r\n");
				break;
			}
			TotalOps += ReadPointTotalOps();
			TotalSolved++;
			u64 ops_per_pnt = TotalOps / TotalSolved;
			double K = (double)ops_per_pnt / pow(2.0, gRange / 2.0);
			printf("Points solved: %d, average K: %.3f (with DP and GPU overheads)\r\n", TotalSolved, K);
			//if (TotalSolved >= 100) break; //dbg
		}
	}
label_end:
	if (gWorkerStopTimedOut)
	{
		printf("Exiting after bounded worker shutdown; CUDA cleanup was skipped because a worker remained blocked.\r\n");
		fflush(stdout);
		fflush(stderr);
		std::_Exit(gFinalSaveFailed ? 2 : 1);
	}
	for (int i = 0; i < GpuCnt; i++)
		delete GpuKangs[i];
	DeInitEc();
	free(pPntList2);
	free(pPntList);
	return gFinalSaveFailed ? 2 : (gRunFailed ? 1 : 0);
}

