(c) 2024-2026, RetiredCoder (RC)

RCKangaroo is free and open-source (GPLv3).
The Windows Visual Studio project targets the VS 2026 `v145` toolset and CUDA 13.5. Set `CudaToolkitDir` if CUDA 13.5 is installed outside its default directory.
This software demonstrates efficient GPU implementation of SOTA v2 Kangaroo method for solving ECDLP. 
It's part #3 of my research, you can find more details here: https://github.com/RetiredC

Discussion thread: https://bitcointalk.org/index.php?topic=5517607


<b>Features:</b>

- Lowest K=1.15, it means 1.8 times less required operations compared to classic method with K=2.1, also it means that you need 1.8 times less memory to store DPs.
- Published stock turbo-kernel figures: about 14.5GH/s for 4090 and 19.3GH/s for 5090. The desktop 170-SM RTX 5090 now uses a separately sourced Stage 10 sm120 turbo cubin by default; see `THIRD_PARTY_KERNELS.md` for its source and license.
- Keeps DP overhead as small as possible.
- Supports ranges up to 170 bits.
- Both Windows and Linux are supported.


<b>Turbo kernels for 4xxx and 5xxx cards:</b>
- Desktop 170-SM RTX 5090 uses the Stage 10 sm120 turbo cubin by default. Pass `-generic` to select the CUDA kernels if the turbo kernel does not work on your system. The original `kernel_sm120.cubin` is retained separately.
- Other sm120 GPUs, including RTX 5090 Laptop GPUs, use generic CUDA kernels by default; pass `-turbo` to opt into the original sm120 cubin. The sm89 turbo kernel remains enabled by default unless `-generic` is passed.
- Cubins are loaded beside the executable or from either of its two parent directories. The Visual Studio `x64/Release` executable therefore finds cubins in the repository root.
- An isolated RTX 5090/CUDA 13.5 range-139, DP-24 solve displayed 22,676–22,710 MKeys/s over 35 seconds with zero errors and saved a Ctrl+C checkpoint. See `THIRD_PARTY_KERNELS.md` for provenance and test scope.
- The stock turbo kernels use RCAsm; the Stage 10 sm120 kernel is assembled from the upstream project's SASS generators.
- "Triple Montgomery trick" (let's name it like that) is applied to reduce GPU resources used for inverse calculation to about 3% only.
- Inverse calculation is masked completely and excluded from the main loop.


<b>Limitations:</b>

- No networking. DP-table checkpoints are supported, but exact GPU walker positions are not saved.


<b>Command line parameters:</b>

<b>-gpu</b>		which GPUs are used, for example, "035" means that GPUs #0, #3 and #5 are used. If not specified, all available GPUs are used. 

<b>-turbo</b>	enable stock turbo on other sm120 GPUs. Desktop 170-SM RTX 5090 and sm89 use turbo by default. This option takes no value.

<b>-generic</b>	select the generic CUDA kernels on any GPU. This option takes no value and cannot be combined with `-turbo`.

<b>-pubkey</b>		public key to solve, both compressed and uncompressed keys are supported. If not specified, software starts in benchmark mode and solves random keys. 

<b>-start</b>		start offset of the key, in hex. Mandatory if "-pubkey" option is specified. For example, for puzzle #85 start offset is "1000000000000000000000". 

<b>-range</b>		bit range of private the key. Mandatory if "-pubkey" option is specified. For example, for puzzle #85 bit range is "84" (84 bits). Must be in range 32...170. 

<b>-dp</b>		DP bits. Must be in range 14...32. Low DP bits values cause larger DB but reduces DP overhead and vice versa. 

<b>-max</b>		option to limit max number of operations. For example, value 5.5 limits number of operations to 5.5 * 1.15 * sqrt(range), software stops when the limit is reached. 

<b>-tames</b>		filename with tames. If file not found, software generates tames (`-max` or `-max-dps` is required) and saves them to the file. If the file is found, software loads tames to speedup solving.

<b>-max-dps</b>	maximum stored DPs when generating a reusable TAME file. This is a practical alternative to `-max` for large ranges.

<b>-checkpoint</b>	path for periodic and Ctrl+C DP-table checkpoints. TAME generation defaults to `<tames-file>.checkpoint` when this option is omitted.

<b>-resume</b>		load a checkpoint and continue the same solve or TAME-generation job. A TAME-generation resume also requires `-tames <final-file>`.

<b>-checkpoint-minutes</b>	minutes between snapshots (default 15, 0 disables periodic snapshots). `-checkpoint-hours` is also accepted.

When public key is solved, software displays it and also writes it to "RESULTS.TXT" file. 

Sample command line for puzzle #85:

RCKangaroo.exe -dp 16 -range 84 -start 1000000000000000000000 -pubkey 0329c4574a4fd8c810b7e42a4b398882b381bcd85e40c6883712912d167c83e73a

Sample command to generate tames:

RCKangaroo.exe -dp 16 -range 76 -tames tames76.dat -max 10

Then you can restart software with same parameters to see less K in benchmark mode or add "-tames tames76.dat" to solve some public key in 76-bit range faster.

<b>Checkpoint and TAME generation:</b>

For a long solve, add `-checkpoint solve.ckpt -checkpoint-minutes 15` to the normal `-pubkey`, `-start`, `-range`, and `-dp` command. Ctrl+C requests an orderly stop and a checkpoint. If a GPU worker does not stop within 30 seconds, the program saves a best-effort snapshot of DPs already ingested by the host and exits; GPU points still in flight may be omitted. If no DP has reached the host database, it reports that no checkpoint was created. Restart with the same search parameters and `-resume solve.ckpt`. A checkpoint includes the accumulated TAME and WILD DP table, the normalized target, and cumulative operation count. The GPU walkers start at new random positions after resuming; their exact positions are not saved. A checkpoint cannot be loaded with `-tames`.

To pre-generate a bounded number of TAME DPs, for example:

`RCKangaroo.exe -gpu 0 -dp 16 -range 139 -tames tames139.dat -max-dps 100000000 -checkpoint tames139.ckpt`

If interrupted, continue with:

`RCKangaroo.exe -gpu 0 -dp 16 -range 139 -tames tames139.dat -max-dps 100000000 -resume tames139.ckpt`

The final `tames139.dat` keeps the original `-tames` file format and is written when the cumulative DP target is reached. Existing checkpoint paths are protected from accidental overwrite; use `-resume` to continue one. The database still grows without a RAM limit, using roughly 40 bytes per DP plus the prefix table. Checkpoints protect accumulated work but do not prevent RAM exhaustion during a long DP16 run on a 64 GB system.

A DP buffer overflow, failed database allocation, or forced worker shutdown marks a checkpoint `INCOMPLETE`. The file still contains valid host DPs, but omitted points cannot be recovered. The warning persists when that checkpoint is resumed and when another checkpoint is saved from it. A run that detects new DP loss exits with an error after saving the available host DPs.


<b>Some notes:</b>

Fastest ECDLP solvers will always use SOTA/SOTA+ method, as it's 1.4/1.5 times faster and requires less memory for DPs compared to the best 3-way kangaroos with K=1.6. 
Even if you already have a faster implementation of kangaroo jumps, incorporating SOTA method will improve it further. 
While adding the necessary loop-handling code will cause you to lose about 5–15% of your current speed, the SOTA method itself will provide a 40% performance increase. 
Overall, this translates to roughly a 25% net improvement, which should not be ignored if your goal is to build a truly fast solver. 


<b>Changelog:</b>

v4.0:

- added turbo kernels (asm) for 4xxx and 5xxx cards, about 14.5GH/s for 4090 and 19.3GH for 5090.
- this version is optimized for 4xxx and 5xxx cards, for older cards use previous versions for best performance.
- added estimation for K with DP overhead.
- some minor changes, fixed some bugs.

v3.1:

- fixed "gpu illegal memory access" bug.
- some small improvements.

v3.0:

- added "-tames" and "-max" options.
- fixed some bugs.

v2.0:

- added support for 30xx, 20xx and 1xxx cards.
- some minor changes.

v1.1:

- added ability to start software on 30xx cards.

v1.0:

- initial release.
