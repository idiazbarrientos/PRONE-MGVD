#!/bin/sh
set -eu
cd "$(dirname "$0")/.."
case "${1:-todo}" in
  todo|texto|escala|extras|ampliar|refinar|completar|song|complemento) ;;
  *) echo "Fase desconocida" >&2; exit 2 ;;
esac
if [ "${1:-todo}" = song ] || [ "${1:-todo}" = todo ]; then
  python src/avance.py --dataset song --ks 10 50 100 --salida resultados/avance/song_confirmado.csv
fi
run() {
  name=$1
  shift
  python src/avance.py --salida "final/datos/$name.csv" "$@"
}
case "${1:-todo}" in
todo|texto) run rcv1 --dataset rcv1 --ks 4 10 50 ;;
esac
case "${1:-todo}" in
todo|escala)
for n in 10000 100000 400000; do
  run n$n --dataset rcv1 --n "$n" --ks 4 --metodos kpp prone
done
run census --dataset census --ks 10 50 --metodos kpp prone
;;
esac
case "${1:-todo}" in
todo|extras)
python final/alternativas.py
python final/controles.py
python final/rss.py
;;
esac
case "${1:-todo}" in
todo|ampliar)
run r_extra --dataset rcv1 --ks 4 10 50 --metodos kpp prone --semillas 3 4
run c_extra --dataset census --ks 10 50 --metodos kpp prone --semillas 3 4
;;
esac
case "${1:-todo}" in
todo|refinar)
run refinados --dataset rcv1 --ks 4 10 50 --metodos kpp_lloyd prone_lloyd minibatch --semillas 3 4
;;
esac
case "${1:-todo}" in
todo|completar)
for n in 10000 100000 400000; do
  run n${n}_extra --dataset rcv1 --n "$n" --ks 4 --metodos kpp prone --semillas 3 4
done
run song_extra --dataset song --ks 10 50 100 --semillas 3 4
;;
esac
case "${1:-todo}" in
todo|complemento)
python final/complemento.py
python final/analisis_extra.py
;;
esac
