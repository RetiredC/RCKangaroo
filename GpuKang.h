// This file is a part of RCKangaroo software
// (c) 2024, RetiredCoder (RC)
// License: GPLv3, see "LICENSE.TXT" file
// https://github.com/RetiredC


#pragma once

#include "Ec.h"
#include "CallCubin.h"
#include <atomic>

#define STATS_WND_SIZE	16

struct EcJMP
{
	EcPoint p;
	EcInt dist;
};

//96bytes size
struct TPointPriv
{
	u64 x[4];
	u64 y[4];
	u64 priv[4];
};

class RCGpuKang
{
private:
	std::atomic<bool> StopFlag{false};
	EcPoint PntToSolve;
	int Range; //in bits
	int DP; //in bits
	Ec ec;

	CriticalSection cr;
	std::vector<int> lsToRestart; //list of kangs to restart
	void DoRestartKangs();
	bool WaitForStartupControl();

	u32* DPs_out = nullptr;
	TKparams Kparams = {};

	EcInt HalfRange;
	EcPoint PntHalfRange;
	EcPoint NegPntHalfRange;
	TPointPriv* RndPnts = nullptr;
	EcJMP* EcJumps1;
	EcJMP* EcJumps2;
	EcJMP* EcJumps3;

	EcPoint PntWild;

	int cur_stats_ind;
	int SpeedStats[STATS_WND_SIZE];

	int Inv_DataSize;

	void GenerateRndDistances();
	bool Start();
	void Release();
#ifdef DEBUG_MODE
	int Dbg_CheckKangs();
#endif

	TCubinCall cc;
	void Asm_CallGpuKernelAB();
public:
	int persistingL2CacheMaxSize;
	int CudaIndex; //gpu index in cuda
	int mpCnt;
	int KangCnt;
	int JumperInd;
	bool Failed;
	std::atomic<bool> WorkerPaused{false};
	std::atomic<bool> WorkerDone{false};

	bool Is5xxx;
	bool UseStage10Cubin = false;
	int sm_inv_cnt; //number of SMs used for inverse calculation

	int CalcKangCnt();
	bool Prepare(EcPoint _PntToSolve, int _Range, int _DP, EcJMP* _EcJumps1, EcJMP* _EcJumps2, EcJMP* _EcJumps3);
	void Stop();
	void Execute();
	void ReleasePrepared();
	void ToRestartKangaroo(int KangInd);

	u32 dbg[256];

	int GetStatsSpeed();
};
