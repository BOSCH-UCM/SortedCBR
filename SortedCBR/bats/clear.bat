@echo off
:: Limpia las carpetas ..\out y ..\tmp

echo Limpiando ..\out
if exist "..\out" (
    rmdir /s /q "..\out" :: /s eliminar todo el contenido, /q no preguntar
)

echo Limpiando ..\tmp
if exist "..\tmp" (
    rmdir /s /q "..\tmp" :: /s eliminar todo el contenido, /q no preguntar
)

echo Carpetas limpiadas con exito.

