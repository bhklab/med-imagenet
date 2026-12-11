# CHANGELOG


## [0.4.3](https://github.com/bhklab/med-imagenet/compare/v0.4.2...v0.4.3) (2026-12-11)


### Bug Fixes

* **query:** numeric rules, unlisted-modality rules, error handling, comma modalities, help text ([#45](https://github.com/bhklab/med-imagenet/issues/45)) ([767b0fc](https://github.com/bhklab/med-imagenet/commit/767b0fce01deb9dbfc3dc2e98a4c160ace778583))

## [0.4.2](https://github.com/bhklab/med-imagenet/compare/v0.4.1...v0.4.2) (2026-10-28)


### Bug Fixes

* remote tar extraction ([#37](https://github.com/bhklab/med-imagenet/issues/37)) ([5818380](https://github.com/bhklab/med-imagenet/commit/581838065b5e7e07a0c0bda00f7c8660f20f73f0))

## [0.4.1](https://github.com/bhklab/med-imagenet/compare/v0.4.0...v0.4.1) (2026-10-27)


### Bug Fixes

* correct remote tar extraction and Python 3.10 zip spooling ([9d7d4a6](https://github.com/bhklab/med-imagenet/commit/9d7d4a66311bd2619743862ad797d0558c0a0a5a))

## [0.4.0](https://github.com/bhklab/med-imagenet/compare/v0.3.1...v0.4.0) (2026-09-17)


### Features

* add more sources ([1e20c4e](https://github.com/bhklab/med-imagenet/commit/1e20c4e5772a77409a2aa8f9a5e2ab92d74e6202))

## [0.3.1](https://github.com/bhklab/med-imagenet/compare/v0.3.0...v0.3.1) (2026-07-13)


### Bug Fixes

* update hugging face size getter to new name ([#26](https://github.com/bhklab/med-imagenet/issues/26)) ([5a73ab2](https://github.com/bhklab/med-imagenet/commit/5a73ab2543d6a1d1da8d6a758a9dbc59e30f543c))


### Documentation

* better help messages for cli tools ([#25](https://github.com/bhklab/med-imagenet/issues/25)) ([a0e74af](https://github.com/bhklab/med-imagenet/commit/a0e74af046b21ac021d9a59a60bc718251776a00))
* update overview png automatically ([#27](https://github.com/bhklab/med-imagenet/issues/27)) ([9a1cf1b](https://github.com/bhklab/med-imagenet/commit/9a1cf1b98e6d4902ea0895eb37fe7c0b26aa16e4))

## [0.3.0](https://github.com/bhklab/med-imagenet/compare/v0.2.1...v0.3.0) (2026-07-09)


### Features

* add badges to README and update classifiers in pyproject.toml ([#20](https://github.com/bhklab/med-imagenet/issues/20)) ([c2b198c](https://github.com/bhklab/med-imagenet/commit/c2b198c94a0db0293f93c84d306922d69f398e95))

## [0.2.1](https://github.com/bhklab/med-imagenet/compare/v0.2.0...v0.2.1) (2026-07-09)


### Bug Fixes

* fixed incorrect username in Publish-To-PyPi action ([081697f](https://github.com/bhklab/med-imagenet/commit/081697f9f666b863b722a8b7c2db833461e2e8ac))
* PyPi publishing github action typo ([c780f33](https://github.com/bhklab/med-imagenet/commit/c780f33289f31c7d9dfb4a6ba2f88011cc1cd36a))
* re-implementing auto-release via release please and pypi publishing actions ([356ce98](https://github.com/bhklab/med-imagenet/commit/356ce98697d9cd63231d9c5f445f79ea6ac11c14))
* updated dependancy for publish-pypi task in pixi.toml ([13e4432](https://github.com/bhklab/med-imagenet/commit/13e4432279cd718fc83b3eb2831fa55b9daeaf1a))

## [0.2.0](https://github.com/bhklab/med-imagenet/compare/v0.1.1...v0.2.0) (2026-07-08)


### Features

* auto release stuff ([#15](https://github.com/bhklab/med-imagenet/issues/15)) ([2d8ba29](https://github.com/bhklab/med-imagenet/commit/2d8ba29be080115c7a471ca13e7d822a1382f1e1))

## v0.1.0 (2026-07-08)

### Bug Fixes

- Change release groups and update GH action to publish on PyPi
  ([`d2f093e`](https://github.com/bhklab/med-imagenet/commit/d2f093ee3c0899d8d329a398c429f2f313603319))

- Docs env
  ([`8597cd9`](https://github.com/bhklab/med-imagenet/commit/8597cd9e7d06ee12678e6bbed6c24feca85b5d73))

- Typo
  ([`f48b06a`](https://github.com/bhklab/med-imagenet/commit/f48b06a4fb46ea5441cb110c2688f77243b91657))

- Update UserStoriesAndArchitecture.md ([#2](https://github.com/bhklab/med-imagenet/pull/2),
  [`0c8f10b`](https://github.com/bhklab/med-imagenet/commit/0c8f10b7b479ac1cb72cf58b9d35c71ded5cacdb))

* minor: update UserStoriesAndArchitecture.md

* fix: revert some changes

* improve formatting for mkdocs site, clarify some points, add glossary a

* chore: add environments parameter to Pixi setup in workflow

---------

Co-authored-by: Jermiah Joseph <jermiahjoseph98@gmail.com>

### Chores

- Fix
  ([`6ae3942`](https://github.com/bhklab/med-imagenet/commit/6ae394287d34332c1b2463a9f14989fa93271f20))

- Update .gitignore to exclude data directories
  ([`e4ec0dc`](https://github.com/bhklab/med-imagenet/commit/e4ec0dcd1feeb1d327ada0c41a2c01ca5562597c))

- Update .gitignore to include additional data directories and file types
  ([`71c5fd8`](https://github.com/bhklab/med-imagenet/commit/71c5fd83de6bceadc9fcd6e79ea7933b1b2b7473))

- Update Pixi setup to version 0.8.3 and Pixi version to 0.42.1
  ([`1f681a2`](https://github.com/bhklab/med-imagenet/commit/1f681a2f3ec9cce4613f518169824bdf24aae3e1))

- Update version + misc
  ([`be3825e`](https://github.com/bhklab/med-imagenet/commit/be3825e48d9bafb75897d217e4850bbb42838e9c))

### Documentation

- Add introduction section with challenges, ethical considerations, evaluation framework, and
  specifications
  ([`07d5b78`](https://github.com/bhklab/med-imagenet/commit/07d5b78197902b91c1a26bf02763e6861c7b52ba))

- Add pds and start format docs
  ([`b6a09f5`](https://github.com/bhklab/med-imagenet/commit/b6a09f5286e975587b77b4efab9c8b40b0166642))

- Add user stories and architecture
  ([`7741239`](https://github.com/bhklab/med-imagenet/commit/77412391c7a68a5a33693445a85eef0b50d21e4f))

- Create MVP-notes.md
  ([`434a017`](https://github.com/bhklab/med-imagenet/commit/434a01796931041b6abb9634cc9057020322192d))

- Enhance project documentation with clearer objectives and structure
  ([`eb37abc`](https://github.com/bhklab/med-imagenet/commit/eb37abc329eef4c4d569e6ad142da19f77f2d3c3))

- Setup
  ([`98539ec`](https://github.com/bhklab/med-imagenet/commit/98539ec8d99392a5979652f0aa0a5a6a973239c2))

- Update MVP-notes.md
  ([`c3ebd8a`](https://github.com/bhklab/med-imagenet/commit/c3ebd8a772901d2d1cedf976b3df6e584dac332c))

### Features

- Add nbia feature with dependencies and update dev dependencies
  ([`f0ad6f2`](https://github.com/bhklab/med-imagenet/commit/f0ad6f2ce90cf051c979f78edf66a234e72c3833))

- Add pandas feature with dependencies in pixi.toml
  ([`3d7f1da`](https://github.com/bhklab/med-imagenet/commit/3d7f1da09375373764adcc394d18d3d9aaf56c1f))

- Automatic github releases
  ([`65211cb`](https://github.com/bhklab/med-imagenet/commit/65211cb5efc4e6404df5eedda9bb78971df20d00))

- Automatic github releases
  ([`6b388af`](https://github.com/bhklab/med-imagenet/commit/6b388af10f832170c9056e188cd0c8f8dd4aa986))

- Automatic github releases
  ([`9db7535`](https://github.com/bhklab/med-imagenet/commit/9db7535c5f190bf46c2585aac32b6ec06418be2c))

- First iter
  ([`f6161b4`](https://github.com/bhklab/med-imagenet/commit/f6161b49b6fcb86073048c60fc95ce40b772d4af))

- Improve nbia query notebook
  ([`fc33e64`](https://github.com/bhklab/med-imagenet/commit/fc33e649b8c2d19a6f499ee68ffd2fe01a779c7e))

- Major refactor to query + switch to parquet
  ([#12](https://github.com/bhklab/med-imagenet/pull/12),
  [`73a80b4`](https://github.com/bhklab/med-imagenet/commit/73a80b41a0e590f9d210d44d158dcd73080f3393))
