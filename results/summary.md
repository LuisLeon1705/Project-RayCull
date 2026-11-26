
== RESUMEN (RTX 3070 + Ryzen 7 5800X; una capa de memoria, H=8, G=4, D=128, S=64, K·S=2048) ==
DDR4: lectura 42.1 GB/s · triada 25.4 GB/s · triada NT 36.8 GB/s (máximos)
Ida y vuelta GPU→CPU→GPU con 16 KiB (p50 / p99 µs):
  cycle_evsync            64.3 /   303.3
  cycle_evspin            64.4 /   299.2
  cycle_evspin_flush      64.3 /   299.8
  cycle_mapped            18.5 /    59.3
  suelo (kernel persistente): p50 1.6 µs · p99 1.9 µs

-- B = 1 flujo(s) por paso · densa ≈ 19.0 µs + 10.206 µs/Ktok (ajuste lineal) --
   ida y vuelta zero-copy (16 KiB): p50 18.5 µs · p99 59.3 µs
   atención K·S=2048 por paso → CPU f16 260 µs · CPU i8 153 µs · GPU zero-copy 337 µs · GPU memcpy 472 µs · GPU VRAM dispersa 32 µs
       N   densa GPU     ping    RC CPU f16     RC CPU i8  RC GPU 0-copy  RC VRAM disp.
    8192      103        23.6           302           195            360             55
   16384      186        23.6           302           195            360             55
   32768      353        23.6           302           195            360             55
   65536      688        23.6           302           195            360             55
  131072     1357        26.9           305           199            364             59
  262144     2694 (extrap.)     26.9           305           199            364             59
  524288     5370 (extrap.)     27.1           306           199            364             59
 1048576    10720 (extrap.)     27.1           306           199            364             59
   N* (densa = RayCull CPU f16) ≈ 27K tokens
   N* (densa = RayCull CPU i8) ≈ 17K tokens
   N* (densa = RayCull GPU zero-copy) ≈ 33K tokens

-- B = 4 flujo(s) por paso · densa ≈ -92.3 µs + 44.524 µs/Ktok (ajuste lineal) --
   ida y vuelta zero-copy (64 KiB): p50 36.4 µs · p99 277.0 µs
   atención K·S=2048 por paso → CPU f16 1118 µs · CPU i8 579 µs · GPU zero-copy 1302 µs · GPU memcpy 1723 µs · GPU VRAM dispersa 105 µs
       N   densa GPU     ping    RC CPU f16     RC CPU i8  RC GPU 0-copy  RC VRAM disp.
    8192      272        32.4          1187           648           1334            138
   16384      637        32.4          1187           648           1334            138
   32768     1367        32.4          1187           648           1334            138
   65536     2826        32.4          1187           648           1334            138
  131072     5743        29.0          1184           645           1330            134
  262144    11579 (extrap.)     29.0          1184           645           1330            134
  524288    23251 (no cabe)     98.6          1253           714           1400            204
 1048576    46594 (no cabe)     98.6          1253           714           1400            204
   N* (densa = RayCull CPU f16) ≈ 28K tokens
   N* (densa = RayCull CPU i8) ≈ 16K tokens
   N* (densa = RayCull GPU zero-copy) ≈ 31K tokens

-- B = 8 flujo(s) por paso · densa ≈ -112.3 µs + 88.976 µs/Ktok (ajuste lineal) --
   ida y vuelta zero-copy (256 KiB): p50 43.4 µs · p99 238.9 µs
   atención K·S=2048 por paso → CPU f16 2472 µs · CPU i8 1114 µs · GPU zero-copy 2615 µs · GPU memcpy 3448 µs · GPU VRAM dispersa 194 µs
       N   densa GPU     ping    RC CPU f16     RC CPU i8  RC GPU 0-copy  RC VRAM disp.
    8192      617        32.4          2548          1190           2648            226
   16384     1345        32.4          2548          1190           2648            226
   32768     2803        32.4          2548          1190           2648            226
   65536     5719        32.4          2548          1190           2648            226
  131072    11550        29.0          2545          1186           2644            223
  262144    23212 (no cabe)     29.0          2545          1186           2644            223
  524288    46537 (no cabe)     98.6          2614          1256           2714            292
 1048576    93186 (no cabe)     98.6          2614          1256           2714            292
   N* (densa = RayCull CPU f16) ≈ 29K tokens
   N* (densa = RayCull CPU i8) ≈ 14K tokens
   N* (densa = RayCull GPU zero-copy) ≈ 30K tokens
