from setuptools import setup, find_packages

package_name = 'pallet_vision_v2'

setup(
    name=package_name,
    version='0.1.0',
    packages=find_packages(exclude=['tests']),
    data_files=[
        ('share/ament_index/resource_index/packages', ['resource/' + package_name]),
        ('share/' + package_name, ['package.xml']),
    ],
    install_requires=[
        'setuptools',
        'pyyaml',
        'numpy<2',
    ],
    zip_safe=True,
    maintainer='Oddness Cencosud',
    maintainer_email='dev@oddness.ai',
    description='Pallet Vision V2 package',
    license='Proprietary',
    tests_require=['pytest'],
)
