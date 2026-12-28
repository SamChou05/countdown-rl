# Build once from the repository root, with an empty Docker context.
# docker build -t "prlab-pytest:$(shasum -a 256 configs/prlab-pytest.Dockerfile | cut -d' ' -f1)" - < configs/prlab-pytest.Dockerfile
FROM python@sha256:df5f432ededef71dda688441d1e57f631b2427541ac6cce5cf65da41745d3f76

# This is the complete dependency closure on the base Linux Python 3.12 image.
# Accept only these wheels. No source builds, repository installs or resolver additions.
RUN <<'BUILD'
set -eu
cat > /tmp/wheels.txt <<'PINS'
pytest==8.4.2 --hash=sha256:872f880de3fc3a5bdc88a11b39c9710c3497a547cfa9320bc3c5e62fbf272e79
pluggy==1.6.0 --hash=sha256:e920276dd6813095e9377c0bc5566d94c932c33b27a3e3945d8389c374dd4746
packaging==25.0 --hash=sha256:29572ef2b1f17581046b3a2227d5c611fb25ec70ca1ba8554b24b0e69331a484
pygments==2.19.2 --hash=sha256:86540386c03d588bb81d44bc3928634ff26449851e99741617ecb9037ee5ec0b
iniconfig==2.1.0 --hash=sha256:9deba5723312380e77435581c6bf4935c94cbfab9b1ed33ef8d238ea168eb760
typing-extensions==4.15.0 --hash=sha256:f0fa19c6845758ab08074a0cfa8b7aecb71c999ca73d62883bc25cc018c4e548
pytest-mock==3.15.1 --hash=sha256:0a25e2eb88fe5168d535041d09a4529a188176ae608a6d249ee65abc0949630d
pytest-asyncio==1.2.0 --hash=sha256:8e17ae5e46d8e7efe51ab6494dd2010f4ca8dae51652aa3c8d55acf50bfb2e99
six==1.17.0 --hash=sha256:4721f391ed90541fddacab5acf947aa0d3dc7d27b2e1e8eda2be8970586c3274
python-dateutil==2.9.0.post0 --hash=sha256:a8b2bc7bffae282281c8140a97d3aa9c14da0b136dfe83f850eea9a5f7470427
pytz==2025.2 --hash=sha256:5ddf76296dd8c44c26eb8f4b6f35488f3ccbf6fbbd7adee0b7262d43f0ec2f00
wcwidth==0.2.14 --hash=sha256:a7bb560c8aee30f9957e5f9895805edd20602f2d7f720186dfd906e82b4982e1
attrs==25.3.0 --hash=sha256:427318ce031701fea540783410126f03899a97ffc6f61596ad581ac2e40e3bc3
hypothesis==6.140.2 --hash=sha256:4524cb84be90961563ef15634e2efe96150bbcce47621a13cff3c1b03a326663
sortedcontainers==2.4.0 --hash=sha256:a163dcaede0f1c021485e957a39245190e74249897e2ae4b2aa38595db237ee0
pretend==1.0.9 --hash=sha256:e389b12b7073604be67845dbe32bf8297360ad9a609b24846fe15d86e0b7dc01
PINS
python -I -m pip --isolated --disable-pip-version-check install --no-cache-dir --no-compile \
    --only-binary=:all: --no-deps --require-hashes -r /tmp/wheels.txt
python -I -m pip --isolated --disable-pip-version-check check
rm /tmp/wheels.txt
BUILD
